//! Kernels de computação (WGSL). Todos usam o mesmo cabeçalho de parâmetros.

pub const HEADER: &str = r#"
struct P { a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, f: vec4<f32> }
@group(0) @binding(0) var<uniform> p: P;
"#;

/// C[batch,m,n] = A[m,k] * B[k,n], com strides livres (transposição "de graça").
/// a=(m,k,n) b=(a_linha,a_col,a_lote,b_linha) c=(b_col,b_lote)
pub const MATMUL: &str = r#"
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
var<workgroup> ta: array<f32, 512>;   // bloco 32x16 de A
var<workgroup> tb: array<vec4<f32>, 128>; // bloco 16x32 de B
@compute @workgroup_size(8, 8)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let m = p.a.x; let k = p.a.y; let n = p.a.z;
  let l = lid.y * 8u + lid.x;
  let row0 = wid.y * 32u; let col0 = wid.x * 32u;
  let oa = wid.z * p.b.z; let ob = wid.z * p.c.y;
  let ar = lid.y * 4u * 16u;
  var r0 = vec4<f32>(0.0); var r1 = vec4<f32>(0.0); var r2 = vec4<f32>(0.0); var r3 = vec4<f32>(0.0);
  for (var k0 = 0u; k0 < k; k0 += 16u) {
    for (var e = l; e < 512u; e += 64u) {
      let i = e / 16u; let j = e % 16u;
      var va = 0.0;
      if (row0 + i < m && k0 + j < k) { va = A[oa + (row0 + i) * p.b.x + (k0 + j) * p.b.y]; }
      ta[e] = va;
    }
    for (var e = l; e < 128u; e += 64u) {
      let q = e / 8u; let c = col0 + (e % 8u) * 4u;
      var v = vec4<f32>(0.0);
      if (k0 + q < k) {
        let base = ob + (k0 + q) * p.b.w;
        for (var j = 0u; j < 4u; j++) { if (c + j < n) { v[j] = B[base + (c + j) * p.c.x]; } }
      }
      tb[e] = v;
    }
    workgroupBarrier();
    for (var q = 0u; q < 16u; q++) {
      let b = tb[q * 8u + lid.x];
      r0 += ta[ar + q] * b;
      r1 += ta[ar + 16u + q] * b;
      r2 += ta[ar + 32u + q] * b;
      r3 += ta[ar + 48u + q] * b;
    }
    workgroupBarrier();
  }
  var acc = array<vec4<f32>, 4>(r0, r1, r2, r3);
  let base = wid.z * m * n;
  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 4u; j++) {
      let y = row0 + lid.y * 4u + i; let x = col0 + lid.x * 4u + j;
      if (y < m && x < n) { C[base + y * n + x] = acc[i][j]; }
    }
  }
}
"#;

/// a=(n, op, nb): out[i] = x[i] (op) y[i % nb]
pub const BINARY: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let i = id.x; if (i >= p.a.x) { return; }
  let x = X[i]; let y = Y[i % p.a.z];
  switch p.a.y { case 0u: { O[i] = x + y; } case 1u: { O[i] = x - y; } default: { O[i] = x * y; } }
}
"#;

/// a=(n, op) f=(escala)
pub const UNARY: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let i = id.x; if (i >= p.a.x) { return; }
  let x = X[i];
  var y = x;
  switch p.a.y {
    case 1u: { y = max(x, 0.0); }
    case 2u: { y = 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x))); }
    case 3u: { y = tanh(x); }
    case 4u: { y = 1.0 / (1.0 + exp(-x)); }
    case 5u: { y = x * p.f.x; }
    case 6u: { y = x / (1.0 + exp(-x)); }
    case 7u: { y = select(0.01 * x, x, x > 0.0); }
    default: {}
  }
  O[i] = y;
}
"#;

/// a=(n, op): out = g * f'(x)
pub const UNARY_GRAD: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let i = id.x; if (i >= p.a.x) { return; }
  let x = X[i];
  var d = 1.0;
  switch p.a.y {
    case 1u: { d = select(0.0, 1.0, x > 0.0); }
    case 2u: {
      let u = 0.7978845608 * (x + 0.044715 * x * x * x);
      let t = tanh(u);
      d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.7978845608 * (1.0 + 0.134145 * x * x);
    }
    case 3u: { let t = tanh(x); d = 1.0 - t * t; }
    case 4u: { let s = 1.0 / (1.0 + exp(-x)); d = s * (1.0 - s); }
    case 6u: { let s = 1.0 / (1.0 + exp(-x)); d = s + x * s * (1.0 - s); }
    case 7u: { d = select(0.01, 1.0, x > 0.0); }
    default: {}
  }
  O[i] = G[i] * d;
}
"#;

/// a=(n, nb): out[j] = soma de g[i] com i % nb == j
pub const REDUCE_MOD: &str = r#"
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  let j = id.x; if (j >= p.a.y) { return; }
  var s = 0.0;
  for (var i = j; i < p.a.x; i += p.a.y) { s += G[i]; }
  O[j] = s;
}
"#;

/// a=(linhas, d, rms): normaliza cada linha (média 0, variância 1); rms=1 não tira a média
pub const NORM: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  let r = id.x; if (r >= p.a.x) { return; }
  let d = p.a.y; let o = r * d;
  var mu = 0.0; for (var j = 0u; j < d; j++) { mu += X[o + j]; } mu /= f32(d);
  if (p.a.z == 1u) { mu = 0.0; }
  var va = 0.0; for (var j = 0u; j < d; j++) { let t = X[o + j] - mu; va += t * t; } va /= f32(d);
  let is_ = inverseSqrt(va + 1e-5);
  for (var j = 0u; j < d; j++) { O[o + j] = (X[o + j] - mu) * is_; }
}
"#;

pub const NORM_GRAD: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> H: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  let r = id.x; if (r >= p.a.x) { return; }
  let d = p.a.y; let o = r * d;
  var mu = 0.0; for (var j = 0u; j < d; j++) { mu += X[o + j]; } mu /= f32(d);
  if (p.a.z == 1u) { mu = 0.0; }
  var va = 0.0; for (var j = 0u; j < d; j++) { let t = X[o + j] - mu; va += t * t; } va /= f32(d);
  let is_ = inverseSqrt(va + 1e-5);
  var mg = 0.0; var mgh = 0.0;
  for (var j = 0u; j < d; j++) { mg += G[o + j]; mgh += G[o + j] * H[o + j]; }
  mg /= f32(d); mgh /= f32(d);
  if (p.a.z == 1u) { mg = 0.0; }
  for (var j = 0u; j < d; j++) { O[o + j] = (G[o + j] - mg - H[o + j] * mgh) * is_; }
}
"#;

/// a=(linhas, d, T): softmax por linha; T>0 aplica máscara causal
pub const SOFTMAX: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  let r = id.x; if (r >= p.a.x) { return; }
  let d = p.a.y; let o = r * d;
  var lim = d; if (p.a.z > 0u) { lim = r % p.a.z + 1u; }
  var mx = -1e30; for (var j = 0u; j < lim; j++) { mx = max(mx, X[o + j] * p.f.x); }
  var s = 0.0; for (var j = 0u; j < lim; j++) { s += exp(X[o + j] * p.f.x - mx); }
  for (var j = 0u; j < d; j++) {
    var v = 0.0; if (j < lim) { v = exp(X[o + j] * p.f.x - mx) / s; }
    O[o + j] = v;
  }
}
"#;

pub const SOFTMAX_GRAD: &str = r#"
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  let r = id.x; if (r >= p.a.x) { return; }
  let d = p.a.y; let o = r * d;
  var s = 0.0; for (var j = 0u; j < d; j++) { s += Y[o + j] * G[o + j]; }
  for (var j = 0u; j < d; j++) { O[o + j] = p.f.x * Y[o + j] * (G[o + j] - s); }
}
"#;

/// a=(n, d)
pub const EMBED: &str = r#"
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> I: array<u32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let e = id.x; let d = p.a.y; if (e >= p.a.x * d) { return; }
  O[e] = W[I[e / d] * d + e % d];
}
"#;

/// Uma invocação por coluna: sem corrida mesmo com tokens repetidos.
pub const EMBED_GRAD: &str = r#"
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> I: array<u32>;
@group(0) @binding(3) var<storage, read_write> W: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  let j = id.x; let d = p.a.y; if (j >= d) { return; }
  for (var i = 0u; i < p.a.x; i++) { W[I[i] * d + j] += G[i * d + j]; }
}
"#;

/// a=(B,T,H,Dh) b=(dir): [B,T,H,Dh] <-> [B,H,T,Dh]
pub const HEADS: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let e = id.x; let B = p.a.x; let T = p.a.y; let H = p.a.z; let D = p.a.w;
  if (e >= B * T * H * D) { return; }
  let d = e % D; var q = e / D;
  if (p.b.x == 0u) {
    let h = q % H; q /= H; let t = q % T; let b = q / T;
    O[((b * H + h) * T + t) * D + d] = X[e];
  } else {
    let h = q % H; q /= H; let t = q % T; let b = q / T;
    O[e] = X[((b * H + h) * T + t) * D + d];
  }
}
"#;

/// a=(linhas, classes): perda por linha e gradiente da média
pub const XENT: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<u32>;
@group(0) @binding(3) var<storage, read_write> L: array<f32>;
@group(0) @binding(4) var<storage, read_write> G: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  let r = id.x; if (r >= p.a.x) { return; }
  let d = p.a.y; let o = r * d;
  var mx = -1e30; for (var j = 0u; j < d; j++) { mx = max(mx, X[o + j]); }
  var s = 0.0; for (var j = 0u; j < d; j++) { s += exp(X[o + j] - mx); }
  let t = Y[r];
  L[r] = log(s) - (X[o + t] - mx);
  let inv = 1.0 / f32(p.a.x);
  for (var j = 0u; j < d; j++) { G[o + j] = (exp(X[o + j] - mx) / s - select(0.0, 1.0, j == t)) * inv; }
}
"#;

/// a=(N,H,W,C) b=(k): NHWC -> [N*H*W, k*k*C] (preenchimento "same")
pub const IM2COL: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let N = p.a.x; let H = p.a.y; let W = p.a.z; let C = p.a.w; let k = p.b.x;
  let cols = k * k * C; let e = id.x;
  if (e >= N * H * W * cols) { return; }
  let col = e % cols; let px = e / cols;
  let c = col % C; let kk = col / C;
  let x = i32(px % W) + i32(kk % k) - i32(k / 2u);
  let y = i32((px / W) % H) + i32(kk / k) - i32(k / 2u);
  let n = px / (W * H);
  var v = 0.0;
  if (x >= 0 && y >= 0 && x < i32(W) && y < i32(H)) { v = X[((n * H + u32(y)) * W + u32(x)) * C + c]; }
  O[e] = v;
}
"#;

pub const COL2IM: &str = r#"
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let N = p.a.x; let H = p.a.y; let W = p.a.z; let C = p.a.w; let k = p.b.x;
  let e = id.x; if (e >= N * H * W * C) { return; }
  let c = e % C; let px = e / C;
  let x = i32(px % W); let y = i32((px / W) % H); let n = px / (W * H);
  var s = 0.0;
  for (var ky = 0u; ky < k; ky++) {
    for (var kx = 0u; kx < k; kx++) {
      let ox = x - i32(kx) + i32(k / 2u); let oy = y - i32(ky) + i32(k / 2u);
      if (ox >= 0 && oy >= 0 && ox < i32(W) && oy < i32(H)) {
        let opx = (n * H + u32(oy)) * W + u32(ox);
        s += G[opx * (k * k * C) + (ky * k + kx) * C + c];
      }
    }
  }
  O[e] = s;
}
"#;

/// a=(N,H,W,C): max-pooling 2x2
pub const POOL: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let N = p.a.x; let H = p.a.y; let W = p.a.z; let C = p.a.w;
  let h = H / 2u; let w = W / 2u;
  let e = id.x; if (e >= N * h * w * C) { return; }
  let c = e % C; let px = e / C; let x = px % w; let y = (px / w) % h; let n = px / (w * h);
  let base = ((n * H + 2u * y) * W + 2u * x) * C + c;
  O[e] = max(max(X[base], X[base + C]), max(X[base + W * C], X[base + W * C + C]));
}
"#;

pub const POOL_GRAD: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let N = p.a.x; let H = p.a.y; let W = p.a.z; let C = p.a.w;
  let h = H / 2u; let w = W / 2u;
  let e = id.x; if (e >= N * H * W * C) { return; }
  let c = e % C; let px = e / C; let x = px % W; let y = (px / W) % H; let n = px / (W * H);
  var v = 0.0;
  if (x < 2u * w && y < 2u * h) {
    let base = ((n * H + (y & ~1u)) * W + (x & ~1u)) * C + c;
    var idx = array<u32, 4>(base, base + C, base + W * C, base + W * C + C);
    var best = idx[0];
    for (var i = 1u; i < 4u; i++) { if (X[idx[i]] > X[best]) { best = idx[i]; } }
    if (best == e) { v = G[((n * h + y / 2u) * w + x / 2u) * C + c]; }
  }
  O[e] = v;
}
"#;

/// a=(linhas, ds, dd, desloc) b=(dir): copia colunas para (0) / de (1) um tensor mais largo; 2 = soma nele
pub const COLS: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let e = id.x; let ds = p.a.y; if (e >= p.a.x * ds) { return; }
  let big = (e / ds) * p.a.z + p.a.w + e % ds;
  switch p.b.x {
    case 0u: { O[big] = X[e]; }
    case 1u: { O[e] = X[big]; }
    default: { O[big] += X[e]; }
  }
}
"#;

/// Posição rotativa. a=(n, T, D) f=(sentido): gira pares (2i, 2i+1) por t·10000^(-2i/D)
pub const ROPE: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let e = id.x; if (e >= p.a.x) { return; }
  let D = p.a.z; let j = e % D; let t = (e / D) % p.a.y;
  let ang = p.f.x * f32(t) * exp(-9.210340372 * f32(j & ~1u) / f32(D));
  if ((j & 1u) == 0u) { O[e] = X[e] * cos(ang) - X[e + 1u] * sin(ang); }
  else { O[e] = X[e - 1u] * sin(ang) + X[e] * cos(ang); }
}
"#;

/// a=(B, T, D) b=(dir): 0 = média em T; 1 = espalha g/T
pub const MEAN: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  let e = id.x; let B = p.a.x; let T = p.a.y; let D = p.a.z;
  if (p.b.x == 0u) {
    if (e >= B * D) { return; }
    let o = (e / D) * T * D + e % D;
    var s = 0.0; for (var t = 0u; t < T; t++) { s += X[o + t * D]; }
    O[e] = s / f32(T);
  } else {
    if (e >= B * T * D) { return; }
    O[e] = X[(e / (T * D)) * D + e % D] / f32(T);
  }
}
"#;

/// a=(N,H,W,C) b=(lado, dir): imagem <-> sequência de recortes [N, h*w, lado*lado*C]
pub const PATCH: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let H = p.a.y; let W = p.a.z; let C = p.a.w; let s = p.b.x;
  let e = id.x; if (e >= p.a.x * H * W * C) { return; }
  let c = e % C; let px = e / C; let x = px % W; let y = (px / W) % H; let n = px / (W * H);
  let q = (((n * (H / s) + y / s) * (W / s) + x / s) * s + y % s) * s + x % s;
  if (p.b.y == 0u) { O[q * C + c] = X[e]; } else { O[e] = X[q * C + c]; }
}
"#;

/// a=(n, semente) f=(p)
pub const DROPOUT: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let i = id.x; if (i >= p.a.x) { return; }
  var h = i * 747796405u + p.a.y * 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  let keep = f32(h >> 8u) / 16777216.0 >= p.f.x;
  O[i] = select(0.0, X[i] / (1.0 - p.f.x), keep);
}
"#;

/// Acumula soma dos quadrados em 64 parciais. a=(n)
pub const SUMSQ: &str = r#"
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 64u, 0u);
  var s = 0.0;
  for (var i = id.x; i < p.a.x; i += 64u) { s += G[i] * G[i]; }
  O[id.x] += s;
}
"#;

/// a=(n, 0=SGD 1=AdamW 2=Lion) b=(t) f=(lr, decaimento, corte, -)
pub const OPTIM: &str = r#"
@group(0) @binding(1) var<storage, read_write> W: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> M: array<f32>;
@group(0) @binding(4) var<storage, read_write> V: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let id = vec2<u32>(gid.x + gid.y * nw.x * 256u, 0u);
  let i = id.x; if (i >= p.a.x) { return; }
  let g = G[i] * p.f.z;
  var w = W[i] * (1.0 - p.f.x * p.f.y);
  if (p.a.y == 1u) {
    let t = f32(p.b.x);
    let m = 0.9 * M[i] + 0.1 * g;
    let v = 0.99 * V[i] + 0.01 * g * g;
    M[i] = m; V[i] = v;
    w -= p.f.x * (m / (1.0 - pow(0.9, t))) / (sqrt(v / (1.0 - pow(0.99, t))) + 1e-8);
  } else if (p.a.y == 2u) {
    // Lion: só o sinal do momento
    w -= p.f.x * sign(0.9 * M[i] + 0.1 * g);
    M[i] = 0.99 * M[i] + 0.01 * g; V[i] = 0.0;
  } else {
    let m = 0.9 * M[i] + g;
    M[i] = m; V[i] = 0.0;
    w -= p.f.x * m;
  }
  W[i] = w;
}
"#;
