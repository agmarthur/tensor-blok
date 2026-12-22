//! Dispositivo Vulkan, buffers reaproveitados e execução dos kernels.
use crate::kernels as k;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub struct Tensor {
    buf: Option<wgpu::Buffer>,
    gpu: Arc<Gpu>,
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            let mut pool = self.gpu.pool.lock().unwrap();
            pool.entry(b.size()).or_default().push(b);
        }
    }
}

impl Tensor {
    pub fn buf(&self) -> &wgpu::Buffer {
        self.buf.as_ref().unwrap()
    }
}

struct Pending {
    enc: Option<wgpu::CommandEncoder>,
    count: usize,
}

pub struct Gpu {
    pub device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
    pool: Mutex<HashMap<u64, Vec<wgpu::Buffer>>>,
    uniforms: Mutex<HashMap<[u32; 16], wgpu::Buffer>>,
    pending: Mutex<Pending>,
    error: Arc<Mutex<Option<String>>>,
    /// bytes em buffers de tensores (em uso + guardados)
    allocated: AtomicUsize,
    pub name: String,
}

#[derive(Clone, Copy, Default)]
pub struct Args {
    pub a: [u32; 4],
    pub b: [u32; 4],
    pub c: [u32; 4],
    pub f: [f32; 4],
}

fn round_size(len: usize) -> u64 {
    ((len.max(4) * 4) as u64 + 255) & !255
}

impl Gpu {
    pub fn new() -> Result<Arc<Gpu>, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("nenhuma GPU Vulkan: {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!("só há Vulkan em CPU ({}); verifique o driver", info.name));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        let error = Arc::new(Mutex::new(None));
        let sink = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            sink.lock().unwrap().get_or_insert(e.to_string());
        }));

        let list: [(&'static str, &str); 24] = [
            ("matmul", k::MATMUL), ("binary", k::BINARY), ("unary", k::UNARY),
            ("unary_grad", k::UNARY_GRAD), ("reduce_mod", k::REDUCE_MOD), ("norm", k::NORM),
            ("norm_grad", k::NORM_GRAD), ("softmax", k::SOFTMAX), ("softmax_grad", k::SOFTMAX_GRAD),
            ("embed", k::EMBED), ("embed_grad", k::EMBED_GRAD), ("heads", k::HEADS),
            ("xent", k::XENT), ("im2col", k::IM2COL), ("col2im", k::COL2IM), ("pool", k::POOL),
            ("pool_grad", k::POOL_GRAD), ("cols", k::COLS), ("dropout", k::DROPOUT),
            ("sumsq", k::SUMSQ), ("optim", k::OPTIM),
            ("rope", k::ROPE), ("mean", k::MEAN), ("patch", k::PATCH),
        ];
        let mut pipes = HashMap::new();
        for (name, src) in list {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(format!("{}{}", k::HEADER, src).into()),
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
            pipes.insert(name, pipe);
        }
        let gpu = Gpu {
            device,
            queue,
            pipes,
            pool: Default::default(),
            uniforms: Default::default(),
            pending: Mutex::new(Pending { enc: None, count: 0 }),
            error,
            allocated: AtomicUsize::new(0),
            name: format!("{} ({:?})", info.name, info.backend),
        };
        gpu.check()?;
        Ok(Arc::new(gpu))
    }

    /// Erro assíncrono do driver (ex.: falta de memória), se houve.
    pub fn check(&self) -> Result<(), String> {
        match self.error.lock().unwrap().take() {
            Some(e) => Err(format!("erro da GPU: {e}")),
            None => Ok(()),
        }
    }

    /// Libera os buffers guardados (ao trocar de modelo).
    pub fn trim(&self) {
        self.flush();
        // só o que estava guardado: tensores vivos continuam contando
        let freed: u64 = self.pool.lock().unwrap().drain().map(|(size, v)| size * v.len() as u64).sum();
        self.allocated.fetch_sub(freed as usize, Ordering::SeqCst);
        self.uniforms.lock().unwrap().clear();
    }

    pub fn allocated(&self) -> usize {
        self.allocated.load(Ordering::SeqCst)
    }

    /// Tensor com conteúdo indefinido.
    pub fn alloc(self: &Arc<Self>, len: usize) -> Tensor {
        let size = round_size(len);
        let buf = self.pool.lock().unwrap().get_mut(&size).and_then(|v| v.pop());
        let buf = buf.unwrap_or_else(|| {
            self.allocated.fetch_add(size as usize, Ordering::SeqCst);
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Tensor { buf: Some(buf), gpu: self.clone() }
    }

    fn encoder<'a>(&self, p: &'a mut Pending) -> &'a mut wgpu::CommandEncoder {
        p.enc.get_or_insert_with(|| self.device.create_command_encoder(&Default::default()))
    }

    pub fn zeros(self: &Arc<Self>, len: usize) -> Tensor {
        let t = self.alloc(len);
        self.clear(&t);
        t
    }

    pub fn clear(&self, t: &Tensor) {
        let mut p = self.pending.lock().unwrap();
        self.encoder(&mut p).clear_buffer(t.buf(), 0, None);
    }

    pub fn flush(&self) {
        let mut p = self.pending.lock().unwrap();
        if let Some(e) = p.enc.take() {
            self.queue.submit([e.finish()]);
        }
        p.count = 0;
    }

    fn write(&self, t: &Tensor, bytes: &[u8]) {
        // write_buffer roda antes dos comandos pendentes: envie-os primeiro.
        self.flush();
        if !bytes.is_empty() {
            self.queue.write_buffer(t.buf(), 0, bytes);
        }
    }

    pub fn upload(self: &Arc<Self>, data: &[f32]) -> Tensor {
        let t = self.alloc(data.len());
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.write(&t, &bytes);
        t
    }

    pub fn upload_u32(self: &Arc<Self>, data: &[u32]) -> Tensor {
        let t = self.alloc(data.len());
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.write(&t, &bytes);
        t
    }

    pub fn read(&self, t: &Tensor, len: usize) -> Vec<f32> {
        let size = (len.max(1) * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            let mut p = self.pending.lock().unwrap();
            self.encoder(&mut p).copy_buffer_to_buffer(t.buf(), 0, &staging, 0, size);
        }
        self.flush();
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = match staging.slice(..).get_mapped_range() {
            Ok(view) => view.chunks_exact(4).take(len).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            // GPU perdida não passa pelo tratador de erros: registre aqui
            Err(e) => {
                self.error.lock().unwrap().get_or_insert(format!("leitura falhou: {e}"));
                vec![f32::NAN; len]
            }
        };
        staging.unmap();
        out
    }

    fn uniform(&self, args: Args) -> wgpu::Buffer {
        let mut words = [0u32; 16];
        words[..4].copy_from_slice(&args.a);
        words[4..8].copy_from_slice(&args.b);
        words[8..12].copy_from_slice(&args.c);
        for i in 0..4 {
            words[12 + i] = args.f[i].to_bits();
        }
        let mut cache = self.uniforms.lock().unwrap();
        if cache.len() > 4096 {
            cache.clear();
        }
        cache
            .entry(words)
            .or_insert_with(|| {
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: 64,
                    usage: wgpu::BufferUsages::UNIFORM,
                    mapped_at_creation: true,
                });
                let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
                buf.slice(..).get_mapped_range_mut().expect("uniform").copy_from_slice(&bytes);
                buf.unmap();
                buf
            })
            .clone()
    }

    pub fn run(&self, name: &str, args: Args, bufs: &[&Tensor], wg: (u32, u32, u32)) {
        // o Vulkan aceita até 65535 grupos por eixo; o kernel lineariza com num_workgroups
        let wg = if wg.0 > 65535 && wg.1 == 1 { (32768, wg.0.div_ceil(32768), wg.2) } else { wg };
        let pipe = &self.pipes[name];
        let uni = self.uniform(args);
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: uni.as_entire_binding() }];
        for (i, t) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: t.buf().as_entire_binding() });
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut p = self.pending.lock().unwrap();
        {
            let mut pass = self.encoder(&mut p).begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(wg.0, wg.1, wg.2);
        }
        p.count += 1;
        // lotes curtos para não travar a tela (a GPU também desenha o desktop)
        if p.count >= 16 {
            if let Some(e) = p.enc.take() {
                self.queue.submit([e.finish()]);
            }
            p.count = 0;
            drop(p);
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
    }
}
