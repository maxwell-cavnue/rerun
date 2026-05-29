//! Lens rectification: turns a distorted camera image into a virtual-pinhole image.
//!
//! Runs a single fullscreen pass that resamples a source texture through a forward
//! lens-distortion model (see `rectify.wgsl`). The result is a new texture of the same
//! format and size, which downstream code feeds into the regular textured-rect path.
//!
//! Modeled on [`super::yuv_converter::YuvFormatConverter`]: a [`Renderer`] used purely as
//! a home for the lazily-created pipeline and a one-shot draw, not a participant in the
//! normal draw phases.

use smallvec::smallvec;

use crate::allocator::create_and_fill_uniform_buffer;
use crate::renderer::{
    DrawData, DrawError, DrawInstruction, DrawableCollectionViewInfo, Renderer,
    screen_triangle_vertex_shader,
};
use crate::wgpu_resources::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, GpuBindGroup, GpuBindGroupLayoutHandle,
    GpuRenderPipelineHandle, GpuShaderModuleHandle, GpuTexture, PipelineLayoutDesc,
    RenderPipelineDesc, SamplerDesc, TextureDesc,
};
use crate::{DrawableCollector, RenderContext, include_shader_module};

/// Lens distortion model selector.
///
/// Keep the discriminants in sync with `rectify.wgsl` (`DISTORTION_MODEL_*`) and with
/// `re_sdk_types::components::DistortionModel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LensDistortionModel {
    /// OpenCV rational polynomial + tangential + thin prism (uses all 12 coefficients).
    OpenCvRationalPolynomial = 1,

    /// Kannala-Brandt fisheye (uses only the first four coefficients).
    KannalaBrandt = 2,
}

/// Everything needed to rectify away a camera's lens distortion.
#[derive(Clone, Copy, Debug)]
pub struct LensRectificationParams {
    /// Which distortion model the coefficients describe.
    pub model: LensDistortionModel,

    /// Distortion coefficients in OpenCV order:
    /// `[k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4]`.
    pub coefficients: [f32; 12],

    /// Pinhole intrinsics packed as `(fx, fy, cx, cy)`.
    pub fx_fy_cx_cy: [f32; 4],
}

mod gpu_data {
    use crate::wgpu_buffer_types;

    /// Keep in sync with `RectifyUniformBuffer` in `rectify.wgsl`.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct UniformBuffer {
        /// Packed distortion coefficients:
        ///   row 0 = (k1, k2, p1, p2)
        ///   row 1 = (k3, k4, k5, k6)
        ///   row 2 = (s1, s2, s3, s4)
        pub distortion_coefficients: [wgpu_buffer_types::Vec4; 3],

        /// Pinhole intrinsics (fx, fy, cx, cy).
        pub fx_fy_cx_cy: wgpu_buffer_types::Vec4,

        /// Output framebuffer resolution in pixels.
        pub output_resolution: [f32; 2],

        /// One of the `DISTORTION_MODEL_*` constants in `rectify.wgsl`.
        pub distortion_model: u32,

        pub _padding: u32,

        // 3 rows of coefficients + 1 row of intrinsics + 1 row of (resolution, model, pad).
        pub _end_padding: [wgpu_buffer_types::PaddingRow; 16 - 3 - 1 - 1],
    }
}

/// A one-shot task that rectifies a single source texture into a freshly allocated target.
pub struct LensRectificationTask {
    bind_group: GpuBindGroup,
    render_pipeline: GpuRenderPipelineHandle,
    target_texture: GpuTexture,
}

impl DrawData for LensRectificationTask {
    type Renderer = LensRectifier;

    fn collect_drawables(
        &self,
        _view_info: &DrawableCollectionViewInfo,
        _collector: &mut DrawableCollector<'_>,
    ) {
        // One-shot pass; doesn't participate in the regular draw phases.
    }
}

impl LensRectificationTask {
    /// Builds a rectification task for `source_texture`.
    ///
    /// The source texture must be a filterable float format (i.e. samplable with a
    /// filtering sampler) — color images and decoded video frames qualify; integer
    /// (depth/segmentation) textures do not. Callers are expected to gate on this.
    pub fn new(
        ctx: &RenderContext,
        source_texture: &GpuTexture,
        params: &LensRectificationParams,
    ) -> Self {
        let size = source_texture.creation_desc.size;
        let format = source_texture.creation_desc.format;
        let renderer = ctx.renderer::<LensRectifier>();

        let target_texture = ctx.gpu_resources.textures.alloc(
            &ctx.device,
            &TextureDesc {
                label: "lens_rectified".into(),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
            },
        );

        let c = params.coefficients;
        let uniform_buffer = create_and_fill_uniform_buffer(
            ctx,
            "LensRectificationTask".into(),
            gpu_data::UniformBuffer {
                distortion_coefficients: [
                    glam::vec4(c[0], c[1], c[2], c[3]).into(),
                    glam::vec4(c[4], c[5], c[6], c[7]).into(),
                    glam::vec4(c[8], c[9], c[10], c[11]).into(),
                ],
                fx_fy_cx_cy: glam::Vec4::from_array(params.fx_fy_cx_cy).into(),
                output_resolution: [size.width as f32, size.height as f32],
                distortion_model: params.model as u32,
                _padding: 0,
                _end_padding: Default::default(),
            },
        );

        let sampler = ctx.gpu_resources.samplers.get_or_create(
            &ctx.device,
            &SamplerDesc {
                label: "lens_rectify_bilinear_clamp".into(),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            },
        );

        let bind_group = ctx.gpu_resources.bind_groups.alloc(
            &ctx.device,
            &ctx.gpu_resources,
            &BindGroupDesc {
                label: "LensRectificationTask::bind_group".into(),
                entries: smallvec![
                    uniform_buffer,
                    BindGroupEntry::DefaultTextureView(source_texture.handle),
                    BindGroupEntry::Sampler(sampler),
                ],
                layout: renderer.bind_group_layout,
            },
        );

        // The pipeline depends on the target format, so we (lazily, via the pool) create
        // one pipeline per distinct color format we encounter.
        let pipeline_layout = ctx.gpu_resources.pipeline_layouts.get_or_create(
            ctx,
            &PipelineLayoutDesc {
                label: "LensRectifier".into(),
                entries: vec![renderer.bind_group_layout],
            },
        );
        let render_pipeline = ctx.gpu_resources.render_pipelines.get_or_create(
            ctx,
            &RenderPipelineDesc {
                label: "LensRectificationTask::render_pipeline".into(),
                pipeline_layout,
                vertex_entrypoint: "main".into(),
                vertex_handle: renderer.vertex_handle,
                fragment_entrypoint: "main".into(),
                fragment_handle: renderer.fragment_handle,
                vertex_buffers: smallvec![],
                render_targets: smallvec![Some(format.into())],
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
            },
        );

        Self {
            bind_group,
            render_pipeline,
            target_texture,
        }
    }

    /// Runs the rectification pass and returns the rectified texture.
    ///
    /// The work is enqueued on the global before-view-builder encoder, guaranteeing the
    /// rectified texture is ready before any view draws with it.
    pub fn rectify(self, ctx: &RenderContext) -> Result<GpuTexture, DrawError> {
        let target_texture = self.target_texture.clone();

        {
            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            let mut pass = encoder
                .get()
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lens_rectify pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_texture.default_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });

            ctx.renderer::<LensRectifier>().draw(
                &ctx.gpu_resources.render_pipelines.resources(),
                crate::draw_phases::DrawPhase::Opaque, // Phase is irrelevant for a one-shot pass.
                &mut pass,
                &[DrawInstruction {
                    draw_data: &self,
                    drawables: &[],
                }],
            )?;
        }

        Ok(target_texture)
    }
}

/// Renderer that owns the lens-rectification shader and bind-group layout.
///
/// Like [`super::yuv_converter::YuvFormatConverter`], this implements [`Renderer`] only to
/// reuse the lazy-creation/storage mechanism; it does not draw during the regular phases.
pub struct LensRectifier {
    vertex_handle: GpuShaderModuleHandle,
    fragment_handle: GpuShaderModuleHandle,
    bind_group_layout: GpuBindGroupLayoutHandle,
}

impl Renderer for LensRectifier {
    type RendererDrawData = LensRectificationTask;

    fn create_renderer(ctx: &RenderContext) -> Self {
        let vertex_handle = screen_triangle_vertex_shader(ctx);

        let bind_group_layout = ctx.gpu_resources.bind_group_layouts.get_or_create(
            &ctx.device,
            &BindGroupLayoutDesc {
                label: "LensRectifier".into(),
                entries: vec![
                    // Uniform buffer with distortion parameters.
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: (std::mem::size_of::<gpu_data::UniformBuffer>()
                                as u64)
                                .try_into()
                                .ok(),
                        },
                        count: None,
                    },
                    // Source (distorted) texture.
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        },
                        count: None,
                    },
                    // Filtering sampler.
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            },
        );

        let fragment_handle = ctx
            .gpu_resources
            .shader_modules
            .get_or_create(ctx, &include_shader_module!("../../shader/rectify.wgsl"));

        Self {
            vertex_handle,
            fragment_handle,
            bind_group_layout,
        }
    }

    fn draw(
        &self,
        render_pipelines: &crate::wgpu_resources::GpuRenderPipelinePoolAccessor<'_>,
        _phase: crate::draw_phases::DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        draw_instructions: &[DrawInstruction<'_, Self::RendererDrawData>],
    ) -> Result<(), DrawError> {
        for DrawInstruction { draw_data, .. } in draw_instructions {
            let pipeline = render_pipelines.get(draw_data.render_pipeline)?;
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &draw_data.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        Ok(())
    }
}
