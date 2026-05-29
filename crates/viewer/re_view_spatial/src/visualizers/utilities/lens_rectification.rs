//! Helper for rectifying a camera image's lens distortion before display.
//!
//! When an image (or video frame) is shown under a [`re_sdk_types::archetypes::Pinhole`]
//! that carries distortion components, we resample it into a virtual-pinhole image so that
//! straight 3D lines overlay as straight 2D segments — matching Foxglove's behavior.
//!
//! The actual GPU work lives in [`re_renderer::resource_managers::LensRectificationTask`];
//! this module is the glue that pulls intrinsics + distortion out of the resolved pinhole
//! and gates which textures we can rectify.

use re_renderer::RenderContext;
use re_renderer::external::wgpu;
use re_renderer::renderer::ColormappedTexture;
use re_renderer::resource_managers::{
    GpuTexture2D, LensDistortionModel, LensRectificationParams, LensRectificationTask,
};
use re_sdk_types::components::DistortionModel;
use re_tf::ResolvedPinholeProjection;

/// Is this a filterable float format we can rectify with a linear sampler?
///
/// Integer formats (used by depth/segmentation images) cannot be sampled with a filtering
/// sampler, and interpolating their values across the distortion would be wrong anyway.
fn is_filterable_color_format(format: wgpu::TextureFormat) -> bool {
    // `sample_type(None, None)` returns the natural sample type of the format.
    matches!(
        format.sample_type(None, None),
        Some(wgpu::TextureSampleType::Float { filterable: true })
    )
}

/// If `resolved_pinhole` has lens distortion and `colormapped` is a plain color texture,
/// return a rectified copy. Otherwise return `colormapped` unchanged.
///
/// Colormapped (depth/segmentation) and integer textures are left untouched in v1 — depth
/// images are visualized via the distortion-aware depth-cloud path instead, and rectifying
/// segmentation labels by interpolation would be incorrect.
pub fn rectify_colormapped_texture_if_distorted(
    render_ctx: &RenderContext,
    ent_path: &re_log_types::EntityPath,
    resolved_pinhole: &ResolvedPinholeProjection,
    colormapped: ColormappedTexture,
) -> ColormappedTexture {
    let (Some(model), Some(coefficients)) = (
        resolved_pinhole.distortion_model,
        resolved_pinhole.distortion_coefficients,
    ) else {
        // No distortion (or only half-specified, already warned about during resolution).
        return colormapped;
    };

    if colormapped.color_mapper.is_on() {
        re_log::warn_once!(
            "Lens rectification is not yet supported for colormapped (depth/segmentation) \
             images at {ent_path}; showing the raw image. Depth images are rectified via the \
             3D depth-cloud path instead."
        );
        return colormapped;
    }

    if !is_filterable_color_format(colormapped.texture.format()) {
        re_log::warn_once!(
            "Lens rectification is not supported for texture format {:?} at {ent_path}; \
             showing the raw image.",
            colormapped.texture.format()
        );
        return colormapped;
    }

    // Extract intrinsics from the pinhole projection matrix (column-major glam::Mat3).
    let k: glam::Mat3 = (*resolved_pinhole.image_from_camera).into();
    let fx = k.col(0)[0];
    let fy = k.col(1)[1];
    let cx = k.col(2)[0];
    let cy = k.col(2)[1];

    let model = match model {
        DistortionModel::OpenCvRationalPolynomial => {
            LensDistortionModel::OpenCvRationalPolynomial
        }
        DistortionModel::KannalaBrandt => LensDistortionModel::KannalaBrandt,
    };

    let params = LensRectificationParams {
        model,
        coefficients: coefficients.0.0,
        fx_fy_cx_cy: [fx, fy, cx, cy],
    };

    let task = LensRectificationTask::new(render_ctx, colormapped.texture.as_ref(), &params);
    match task.rectify(render_ctx) {
        Ok(rectified) => {
            match GpuTexture2D::new(rectified, colormapped.texture.alpha_channel_usage()) {
                Some(texture) => ColormappedTexture {
                    texture,
                    ..colormapped
                },
                None => colormapped,
            }
        }
        Err(err) => {
            re_log::warn_once!("Failed to rectify lens distortion at {ent_path}: {err}");
            colormapped
        }
    }
}
