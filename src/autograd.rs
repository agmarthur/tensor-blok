//! Fita de diferenciação automática sobre tensores na GPU.
use crate::gpu::{Args, Gpu, Tensor};
use std::sync::Arc;

pub type Var = usize;
type Back = Box<dyn Fn(&Tensor) -> Vec<Option<Tensor>>>;

struct Node {
    val: Arc<Tensor>,
    shape: Vec<usize>,
    parents: Vec<Var>,
    back: Option<Back>,
    needs: bool,
    /// nó que é um recorte de colunas do pai: (linhas, ds, largura, deslocamento)
    slice: Option<[usize; 4]>,
}

pub struct Tape {
    pub gpu: Arc<Gpu>,
    nodes: Vec<Node>,
    grads: Vec<Option<Tensor>>,
    pub train: bool,
    pub seed: u32,
    empty: Arc<Tensor>,
}

fn wg(n: usize, size: usize) -> u32 {
    n.div_ceil(size).max(1) as u32
}
fn args(a: [usize; 4]) -> Args {
    Args { a: a.map(|v| v as u32), ..Default::default() }
}

// ---------- operações cruas (sem gradiente) ----------
pub fn binary(g: &Arc<Gpu>, x: &Tensor, y: &Tensor, n: usize, ny: usize, op: usize) -> Tensor {
    let o = g.alloc(n);
    g.run("binary", args([n, op, ny, 0]), &[x, y, &o], (wg(n, 256), 1, 1));
    o
}
fn unary(g: &Arc<Gpu>, x: &Tensor, n: usize, op: usize, scale: f32) -> Tensor {
    let o = g.alloc(n);
    let mut a = args([n, op, 0, 0]);
    a.f[0] = scale;
    g.run("unary", a, &[x, &o], (wg(n, 256), 1, 1));
    o
}
/// soma g[i] em o[i % nb]; o resultado tem `full` elementos (o resto é zero)
fn reduce_mod(g: &Arc<Gpu>, x: &Tensor, n: usize, nb: usize, full: usize) -> Tensor {
    let o = if full > nb { g.zeros(full) } else { g.alloc(full) };
    g.run("reduce_mod", args([n, nb, 0, 0]), &[x, &o], (wg(nb, 64), 1, 1));
    o
}
#[derive(Clone, Copy)]
struct Mm {
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    /// strides (linha, coluna, lote)
    a: [usize; 3],
    b: [usize; 3],
}
fn matmul(g: &Arc<Gpu>, x: &Tensor, y: &Tensor, s: Mm) -> Tensor {
    let o = g.alloc(s.batch * s.m * s.n);
    let u = |v: usize| v as u32;
    let a = Args {
        a: [u(s.m), u(s.k), u(s.n), 0],
        b: [u(s.a[0]), u(s.a[1]), u(s.a[2]), u(s.b[0])],
        c: [u(s.b[1]), u(s.b[2]), 0, 0],
        f: [0.0; 4],
    };
    g.run("matmul", a, &[x, y, &o], (wg(s.n, 32), wg(s.m, 32), u(s.batch)));
    o
}

impl Tape {
    pub fn new(gpu: Arc<Gpu>, train: bool, seed: u32) -> Tape {
        let empty = Arc::new(gpu.alloc(1));
        Tape { gpu, nodes: Vec::new(), grads: Vec::new(), train, seed, empty }
    }

    pub fn shape(&self, v: Var) -> &[usize] {
        &self.nodes[v].shape
    }
    pub fn len(&self, v: Var) -> usize {
        self.nodes[v].shape.iter().product()
    }
    pub fn value(&self, v: Var) -> Arc<Tensor> {
        self.nodes[v].val.clone()
    }
    pub fn read(&self, v: Var) -> Vec<f32> {
        self.gpu.read(&self.nodes[v].val, self.len(v))
    }

    /// Solta o valor de um nó que nenhuma operação seguinte vai ler.
    /// Quem precisar dele na volta já guardou a própria referência.
    pub fn free(&mut self, v: Var) {
        self.nodes[v].val = self.empty.clone();
    }

    pub fn leaf(&mut self, val: Arc<Tensor>, shape: Vec<usize>, needs: bool) -> Var {
        self.nodes.push(Node { val, shape, parents: vec![], back: None, needs, slice: None });
        self.nodes.len() - 1
    }

    fn push(&mut self, val: Tensor, shape: Vec<usize>, parents: Vec<Var>, back: Back) -> Var {
        let needs = parents.iter().any(|&p| self.nodes[p].needs);
        self.nodes.push(Node { val: Arc::new(val), shape, parents, back: if needs { Some(back) } else { None }, needs, slice: None });
        self.nodes.len() - 1
    }

    pub fn reshape(&mut self, x: Var, shape: Vec<usize>) -> Var {
        let n = self.len(x);
        assert_eq!(n, shape.iter().product::<usize>());
        let val = self.value(x);
        let needs = self.nodes[x].needs;
        let back: Back = {
            let g = self.gpu.clone();
            Box::new(move |d| vec![Some(unary(&g, d, n, 0, 1.0))])
        };
        self.nodes.push(Node { val, shape, parents: vec![x], back: needs.then_some(back), needs, slice: None });
        self.nodes.len() - 1
    }

    /// [.., K] x W[K, N] -> [.., N]
    pub fn matmul_w(&mut self, x: Var, w: Var) -> Var {
        let g = self.gpu.clone();
        let (k, n) = (self.shape(w)[0], self.shape(w)[1]);
        let m = self.len(x) / k;
        let (xv, wv) = (self.value(x), self.value(w));
        let out = matmul(&g, &xv, &wv, Mm { batch: 1, m, k, n, a: [k, 1, 0], b: [n, 1, 0] });
        let mut shape = self.shape(x).to_vec();
        *shape.last_mut().unwrap() = n;
        self.push(out, shape, vec![x, w], Box::new(move |d| {
            let dx = matmul(&g, d, &wv, Mm { batch: 1, m, k: n, n: k, a: [n, 1, 0], b: [1, n, 0] });
            let dw = matmul(&g, &xv, d, Mm { batch: 1, m: k, k: m, n, a: [1, k, 0], b: [n, 1, 0] });
            vec![Some(dx), Some(dw)]
        }))
    }

    /// Lotes [B, M, K] x [B, K, N]; com `tb`, b é [B, N, K] e usa-se b transposto.
    pub fn bmm(&mut self, a: Var, b: Var, tb: bool) -> Var {
        let g = self.gpu.clone();
        let (batch, m, k) = (self.shape(a)[0], self.shape(a)[1], self.shape(a)[2]);
        let n = if tb { self.shape(b)[1] } else { self.shape(b)[2] };
        let (av, bv) = (self.value(a), self.value(b));
        let bs = if tb { [1, k, k * n] } else { [n, 1, k * n] };
        let out = matmul(&g, &av, &bv, Mm { batch, m, k, n, a: [k, 1, m * k], b: bs });
        self.push(out, vec![batch, m, n], vec![a, b], Box::new(move |d| {
            // d: [B, M, N]
            let (da, db);
            if tb {
                // da = d·b ; db = dᵀ·a
                da = matmul(&g, d, &bv, Mm { batch, m, k: n, n: k, a: [n, 1, m * n], b: [k, 1, n * k] });
                db = matmul(&g, d, &av, Mm { batch, m: n, k: m, n: k, a: [1, n, m * n], b: [k, 1, m * k] });
            } else {
                // da = d·bᵀ ; db = aᵀ·d
                da = matmul(&g, d, &bv, Mm { batch, m, k: n, n: k, a: [n, 1, m * n], b: [1, n, k * n] });
                db = matmul(&g, &av, d, Mm { batch, m: k, k: m, n, a: [1, k, m * k], b: [n, 1, m * n] });
            }
            vec![Some(da), Some(db)]
        }))
    }

    /// x + y, onde y se repete (broadcast) ao longo de x; só os primeiros `ny` de y são usados
    pub fn add_b(&mut self, x: Var, y: Var, ny: usize) -> Var {
        let g = self.gpu.clone();
        let (n, full) = (self.len(x), self.len(y));
        let out = binary(&g, &self.value(x), &self.value(y), n, ny, 0);
        let shape = self.shape(x).to_vec();
        self.push(out, shape, vec![x, y], Box::new(move |d| {
            let dx = unary(&g, d, n, 0, 1.0);
            let dy = if ny == n && full == n { unary(&g, d, n, 0, 1.0) } else { reduce_mod(&g, d, n, ny, full) };
            vec![Some(dx), Some(dy)]
        }))
    }

    /// x * y com y repetido ao longo de x
    pub fn mul_b(&mut self, x: Var, y: Var) -> Var {
        let g = self.gpu.clone();
        let (n, ny) = (self.len(x), self.len(y));
        let (xv, yv) = (self.value(x), self.value(y));
        let out = binary(&g, &xv, &yv, n, ny, 2);
        let shape = self.shape(x).to_vec();
        self.push(out, shape, vec![x, y], Box::new(move |d| {
            let dx = binary(&g, d, &yv, n, ny, 2);
            let p = binary(&g, d, &xv, n, n, 2);
            let dy = if ny == n { p } else { reduce_mod(&g, &p, n, ny, ny) };
            vec![Some(dx), Some(dy)]
        }))
    }

    pub fn scale(&mut self, x: Var, s: f32) -> Var {
        let g = self.gpu.clone();
        let n = self.len(x);
        let out = unary(&g, &self.value(x), n, 5, s);
        let shape = self.shape(x).to_vec();
        self.push(out, shape, vec![x], Box::new(move |d| vec![Some(unary(&g, d, n, 5, s))]))
    }

    /// 1=ReLU 2=GELU 3=tanh 4=sigmoide 6=SiLU 7=LeakyReLU
    pub fn activation(&mut self, x: Var, op: usize) -> Var {
        let g = self.gpu.clone();
        let n = self.len(x);
        let xv = self.value(x);
        let out = unary(&g, &xv, n, op, 1.0);
        let shape = self.shape(x).to_vec();
        self.push(out, shape, vec![x], Box::new(move |d| {
            let o = g.alloc(n);
            g.run("unary_grad", args([n, op, 0, 0]), &[&xv, d, &o], (wg(n, 256), 1, 1));
            vec![Some(o)]
        }))
    }

    /// normalização por linha (última dimensão), sem parâmetros; `rms` não subtrai a média
    pub fn normalize(&mut self, x: Var, rms: bool) -> Var {
        let g = self.gpu.clone();
        let d = *self.shape(x).last().unwrap();
        let n = self.len(x);
        let rows = n / d;
        let xv = self.value(x);
        let h = Arc::new(g.alloc(n));
        g.run("norm", args([rows, d, rms as usize, 0]), &[&xv, &h], (wg(rows, 64), 1, 1));
        let needs = self.nodes[x].needs;
        let shape = self.shape(x).to_vec();
        let hv = h.clone();
        let back: Back = Box::new(move |gr| {
            let o = g.alloc(n);
            g.run("norm_grad", args([rows, d, rms as usize, 0]), &[&xv, &hv, gr, &o], (wg(rows, 64), 1, 1));
            vec![Some(o)]
        });
        self.nodes.push(Node { val: h, shape, parents: vec![x], back: needs.then_some(back), needs, slice: None });
        self.nodes.len() - 1
    }

    /// softmax(x · escala) por linha, com máscara causal opcional
    pub fn softmax(&mut self, x: Var, causal: bool, scale: f32) -> Var {
        let g = self.gpu.clone();
        let shape = self.shape(x).to_vec();
        let d = *shape.last().unwrap();
        let n = self.len(x);
        let rows = n / d;
        let t = if causal { shape[shape.len() - 2] } else { 0 };
        let y = Arc::new(g.alloc(n));
        let mut a = args([rows, d, t, 0]);
        a.f[0] = scale;
        g.run("softmax", a, &[&self.value(x), &y], (wg(rows, 64), 1, 1));
        let needs = self.nodes[x].needs;
        let yv = y.clone();
        let back: Back = Box::new(move |gr| {
            let o = g.alloc(n);
            let mut a = args([rows, d, 0, 0]);
            a.f[0] = scale;
            g.run("softmax_grad", a, &[&yv, gr, &o], (wg(rows, 64), 1, 1));
            vec![Some(o)]
        });
        self.nodes.push(Node { val: y, shape, parents: vec![x], back: needs.then_some(back), needs, slice: None });
        self.nodes.len() - 1
    }

    pub fn embed(&mut self, w: Var, ids: &[u32], shape: Vec<usize>) -> Var {
        let g = self.gpu.clone();
        let d = self.shape(w)[1];
        let full = self.len(w);
        let n = ids.len();
        let ids = g.upload_u32(ids);
        let out = g.alloc(n * d);
        g.run("embed", args([n, d, 0, 0]), &[&self.value(w), &ids, &out], (wg(n * d, 256), 1, 1));
        let mut s = shape;
        s.push(d);
        self.push(out, s, vec![w], Box::new(move |gr| {
            let dw = g.zeros(full);
            g.run("embed_grad", args([n, d, 0, 0]), &[gr, &ids, &dw], (wg(d, 64), 1, 1));
            vec![Some(dw)]
        }))
    }

    /// [B,T,H*Dh] -> [B*H, T, Dh]
    pub fn split_heads(&mut self, x: Var, heads: usize) -> Var {
        let (b, t, d) = (self.shape(x)[0], self.shape(x)[1], self.shape(x)[2]);
        self.heads(x, [b, t, heads, d / heads], 0, vec![b * heads, t, d / heads])
    }
    /// [B*H, T, Dh] -> [B,T,H*Dh]
    pub fn merge_heads(&mut self, x: Var, heads: usize) -> Var {
        let (bh, t, dh) = (self.shape(x)[0], self.shape(x)[1], self.shape(x)[2]);
        self.heads(x, [bh / heads, t, heads, dh], 1, vec![bh / heads, t, heads * dh])
    }
    fn heads(&mut self, x: Var, dims: [usize; 4], dir: u32, shape: Vec<usize>) -> Var {
        let g = self.gpu.clone();
        let n = self.len(x);
        let run = move |g: &Arc<Gpu>, src: &Tensor, dir: u32| {
            let o = g.alloc(n);
            let mut a = args(dims);
            a.b[0] = dir;
            g.run("heads", a, &[src, &o], (wg(n, 256), 1, 1));
            o
        };
        let out = run(&g, &self.value(x), dir);
        self.push(out, shape, vec![x], Box::new(move |d| vec![Some(run(&g, d, 1 - dir))]))
    }

    /// [N,H,W,C] -> [N,H,W,k*k*C]
    pub fn im2col(&mut self, x: Var, k: usize) -> Var {
        let g = self.gpu.clone();
        let s = self.shape(x).to_vec();
        let n = self.len(x);
        let total = n * k * k;
        let out = g.alloc(total);
        let mut a = args([s[0], s[1], s[2], s[3]]);
        a.b[0] = k as u32;
        g.run("im2col", a, &[&self.value(x), &out], (wg(total, 256), 1, 1));
        let shape = vec![s[0], s[1], s[2], k * k * s[3]];
        self.push(out, shape, vec![x], Box::new(move |d| {
            let o = g.alloc(n);
            let mut a = args([s[0], s[1], s[2], s[3]]);
            a.b[0] = k as u32;
            g.run("col2im", a, &[d, &o], (wg(n, 256), 1, 1));
            vec![Some(o)]
        }))
    }

    pub fn maxpool(&mut self, x: Var) -> Var {
        let g = self.gpu.clone();
        let s = self.shape(x).to_vec();
        let n = self.len(x);
        let xv = self.value(x);
        let shape = vec![s[0], s[1] / 2, s[2] / 2, s[3]];
        let m: usize = shape.iter().product();
        let out = g.alloc(m);
        g.run("pool", args([s[0], s[1], s[2], s[3]]), &[&xv, &out], (wg(m, 256), 1, 1));
        self.push(out, shape, vec![x], Box::new(move |d| {
            let o = g.alloc(n);
            g.run("pool_grad", args([s[0], s[1], s[2], s[3]]), &[&xv, d, &o], (wg(n, 256), 1, 1));
            vec![Some(o)]
        }))
    }

    pub fn concat(&mut self, x: Var, y: Var) -> Var {
        let g = self.gpu.clone();
        let (dx, dy) = (*self.shape(x).last().unwrap(), *self.shape(y).last().unwrap());
        let rows = self.len(x) / dx;
        let d = dx + dy;
        let copy = move |g: &Arc<Gpu>, src: &Tensor, dst: &Tensor, ds: usize, off: usize, dir: u32| {
            let mut a = args([rows, ds, d, off]);
            a.b[0] = dir;
            g.run("cols", a, &[src, dst], (wg(rows * ds, 256), 1, 1));
        };
        let out = g.alloc(rows * d);
        copy(&g, &self.value(x), &out, dx, 0, 0);
        copy(&g, &self.value(y), &out, dy, dx, 0);
        let mut shape = self.shape(x).to_vec();
        *shape.last_mut().unwrap() = d;
        self.push(out, shape, vec![x, y], Box::new(move |gr| {
            let a = g.alloc(rows * dx);
            let b = g.alloc(rows * dy);
            copy(&g, gr, &a, dx, 0, 1);
            copy(&g, gr, &b, dy, dx, 1);
            vec![Some(a), Some(b)]
        }))
    }

    /// Vê x como linhas de `width` e recorta `ds` colunas a partir de `off`.
    /// O gradiente é somado direto no do pai, sem criar um tensor cheio por recorte.
    pub fn slice_cols(&mut self, x: Var, width: usize, off: usize, ds: usize) -> Var {
        let rows = self.len(x) / width;
        let out = self.gpu.alloc(rows * ds);
        let mut a = args([rows, ds, width, off]);
        a.b[0] = 1;
        self.gpu.run("cols", a, &[&self.value(x), &out], (wg(rows * ds, 256), 1, 1));
        let v = self.push(out, vec![rows, ds], vec![x], Box::new(|_| vec![None]));
        self.nodes[v].slice = Some([rows, ds, width, off]);
        v
    }

    /// T tensores [B, D] -> [B, T, D]
    pub fn stack(&mut self, xs: &[Var]) -> Var {
        let g = self.gpu.clone();
        let (b, d, t) = (self.shape(xs[0])[0], self.shape(xs[0])[1], xs.len());
        let out = g.alloc(b * t * d);
        let copy = move |g: &Arc<Gpu>, src: &Tensor, dst: &Tensor, i: usize, dir: u32| {
            let mut a = args([b, d, t * d, i * d]);
            a.b[0] = dir;
            g.run("cols", a, &[src, dst], (wg(b * d, 256), 1, 1));
        };
        for (i, &x) in xs.iter().enumerate() {
            copy(&g, &self.value(x), &out, i, 0);
        }
        self.push(out, vec![b, t, d], xs.to_vec(), Box::new(move |gr| {
            (0..t)
                .map(|i| {
                    let o = g.alloc(b * d);
                    copy(&g, gr, &o, i, 1);
                    Some(o)
                })
                .collect()
        }))
    }

    /// Operação linear cuja volta é o mesmo kernel com outros argumentos.
    fn linear_op(&mut self, x: Var, kernel: &'static str, fwd: Args, back: Args, shape: Vec<usize>, group: usize) -> Var {
        let g = self.gpu.clone();
        let (n, m) = (self.len(x), shape.iter().product::<usize>());
        let groups = (wg(n.max(m), group), 1, 1);
        let out = g.alloc(m);
        g.run(kernel, fwd, &[&self.value(x), &out], groups);
        self.push(out, shape, vec![x], Box::new(move |d| {
            let o = g.alloc(n);
            g.run(kernel, back, &[d, &o], groups);
            vec![Some(o)]
        }))
    }

    /// Posição rotativa em [B, T, D], D par.
    pub fn rope(&mut self, x: Var) -> Var {
        let s = self.shape(x).to_vec();
        let mut a = args([self.len(x), s[1], s[2], 0]);
        let mut b = a;
        a.f[0] = 1.0;
        b.f[0] = -1.0;
        self.linear_op(x, "rope", a, b, s, 256)
    }

    /// Média sobre tudo que fica entre o lote e a última dimensão.
    pub fn mean(&mut self, x: Var) -> Var {
        let (b, d) = (self.shape(x)[0], *self.shape(x).last().unwrap());
        let a = args([b, self.len(x) / (b * d), d, 0]);
        let mut back = a;
        back.b[0] = 1;
        self.linear_op(x, "mean", a, back, vec![b, d], 64)
    }

    /// Imagem [N,H,W,C] -> [N, (H/s)(W/s), s·s·C]; s divide H e W.
    pub fn patches(&mut self, x: Var, s: usize) -> Var {
        let d = self.shape(x).to_vec();
        let mut a = args([d[0], d[1], d[2], d[3]]);
        a.b[0] = s as u32;
        let mut back = a;
        back.b[1] = 1;
        self.linear_op(x, "patch", a, back, vec![d[0], d[1] / s * (d[2] / s), s * s * d[3]], 256)
    }

    pub fn dropout(&mut self, x: Var, p: f32) -> Var {
        if !self.train || p <= 0.0 {
            return x;
        }
        let g = self.gpu.clone();
        let n = self.len(x);
        self.seed = self.seed.wrapping_add(1);
        let mut a = args([n, 0, 0, 0]);
        a.a[1] = self.seed;
        a.f[0] = p.min(0.95);
        let run = move |g: &Arc<Gpu>, src: &Tensor| {
            let o = g.alloc(n);
            g.run("dropout", a, &[src, &o], (wg(n, 256), 1, 1));
            o
        };
        let out = run(&g, &self.value(x));
        let shape = self.shape(x).to_vec();
        self.push(out, shape, vec![x], Box::new(move |d| vec![Some(run(&g, d))]))
    }

    /// Entropia cruzada média; devolve a perda e o gradiente dos logits.
    pub fn cross_entropy(&self, logits: Var, targets: &[u32]) -> (f32, Tensor) {
        let g = &self.gpu;
        let d = *self.shape(logits).last().unwrap();
        let rows = targets.len();
        let t = g.upload_u32(targets);
        let loss = g.alloc(rows);
        let grad = g.alloc(rows * d);
        g.run("xent", args([rows, d, 0, 0]), &[&self.value(logits), &t, &loss, &grad], (wg(rows, 64), 1, 1));
        let l = g.read(&loss, rows);
        (l.iter().sum::<f32>() / rows as f32, grad)
    }

    /// Erro quadrático médio.
    pub fn mse(&self, out: Var, targets: &[f32]) -> (f32, Tensor) {
        let g = &self.gpu;
        let n = self.len(out);
        let t = g.upload(targets);
        let diff = binary(g, &self.value(out), &t, n, n, 1);
        let grad = unary(g, &diff, n, 5, 2.0 / n as f32);
        let d = g.read(&diff, n);
        (d.iter().map(|v| v * v).sum::<f32>() / n as f32, grad)
    }

    pub fn backward(&mut self, out: Var, grad: Tensor) {
        self.grads = (0..self.nodes.len()).map(|_| None).collect();
        self.grads[out] = Some(grad);
        for i in (0..=out).rev() {
            if self.nodes[i].back.is_none() {
                continue;
            }
            let Some(d) = self.grads[i].take() else { continue };
            if let Some([rows, ds, width, off]) = self.nodes[i].slice {
                let p = self.nodes[i].parents[0];
                self.nodes[i].back = None;
                self.free(i);
                if self.nodes[p].needs {
                    let full = self.len(p);
                    let acc = self.grads[p].take().unwrap_or_else(|| self.gpu.zeros(full));
                    let mut a = args([rows, ds, width, off]);
                    a.b[0] = 2;
                    self.gpu.run("cols", a, &[&d, &acc], (wg(rows * ds, 256), 1, 1));
                    self.grads[p] = Some(acc);
                }
                continue;
            }
            // tudo que vem depois deste nó já foi processado: libere-o
            let back = self.nodes[i].back.take().unwrap();
            self.free(i);
            let parts = back(&d);
            drop((back, d));
            for (&p, part) in self.nodes[i].parents.iter().zip(parts) {
                let Some(part) = part else { continue };
                if !self.nodes[p].needs {
                    continue;
                }
                self.grads[p] = Some(match self.grads[p].take() {
                    None => part,
                    Some(acc) => {
                        let n = self.len(p);
                        binary(&self.gpu, &acc, &part, n, n, 0)
                    }
                });
            }
        }
    }

    pub fn take_grad(&mut self, v: Var) -> Option<Tensor> {
        self.grads.get_mut(v).and_then(|g| g.take())
    }
}
