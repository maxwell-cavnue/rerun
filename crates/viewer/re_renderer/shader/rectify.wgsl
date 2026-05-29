// Lens rectification shader: takes a distorted camera image (the source texture)
// and produces a virtual-pinhole rectified image at the output framebuffer.
//
// Drawn as a fullscreen pass with `screen_triangle_vertex.wgsl`; the fragment
// shader is invoked once per output pixel. For each output pixel we:
//   1. Compute the corresponding undistorted normalized camera coordinate from the
//      pinhole intrinsics K (using the inverse of the pixel <-> normalized mapping).
//   2. Apply the configured forward distortion model to that coordinate.
//   3. Map the distorted normalized coordinate back to a source-texture UV in [0, 1]
//      and sample the source there.
//
// Pixels whose distorted source coordinate falls outside the source image are
// rendered transparent so the downstream textured-rect path can compose them
// naturally.
//
// MIRROR: pinhole_distortion.rs (CPU forward/inverse) — keep in sync.

#import <./screen_triangle_vertex.wgsl>
#import <./types.wgsl>

// Keep in sync with `RectifyUniformBuffer` in `rectify.rs`.
const DISTORTION_MODEL_NONE: u32 = 0u;
const DISTORTION_MODEL_OPENCV_RATIONAL_POLYNOMIAL: u32 = 1u;
const DISTORTION_MODEL_KANNALA_BRANDT: u32 = 2u;

const RADIAL_DEN_EPSILON: f32 = 1e-12;

struct RectifyUniformBuffer {
    /// Packed distortion coefficients in OpenCV order:
    ///   coeffs[0] = (k1, k2, p1, p2)
    ///   coeffs[1] = (k3, k4, k5, k6)
    ///   coeffs[2] = (s1, s2, s3, s4)
    ///
    /// For Kannala-Brandt fisheye, only the first four floats are used
    /// (interpreted as k1..k4).
    distortion_coefficients: array<vec4f, 3>,

    /// Pinhole intrinsics packed as (fx, fy, cx, cy).
    fx_fy_cx_cy: vec4f,

    /// Output framebuffer resolution in pixels (width, height).
    output_resolution: vec2f,

    /// One of `DISTORTION_MODEL_*`.
    distortion_model: u32,

    _padding: u32,
};

// This pass does not use the global bindings (no camera/frame uniforms needed),
// so our single bind group lives at group 0 — same convention as the YUV converter.
@group(0) @binding(0)
var<uniform> rectify_info: RectifyUniformBuffer;

@group(0) @binding(1)
var source_texture: texture_2d<f32>;

@group(0) @binding(2)
var source_sampler: sampler;

// OpenCV "rational polynomial + tangential + thin prism" forward distortion.
//
// Takes a normalized camera-space coordinate (X/Z, Y/Z) and returns the
// distorted normalized coordinate. The result is then mapped through the
// intrinsic matrix to a pixel coordinate.
fn forward_distort_radtan(x: f32, y: f32) -> vec2f {
    let c0 = rectify_info.distortion_coefficients[0]; // k1, k2, p1, p2
    let c1 = rectify_info.distortion_coefficients[1]; // k3, k4, k5, k6
    let c2 = rectify_info.distortion_coefficients[2]; // s1, s2, s3, s4

    let r2 = x * x + y * y;
    let r4 = r2 * r2;
    let r6 = r4 * r2;

    let num = 1.0 + c0.x * r2 + c0.y * r4 + c1.x * r6;
    let den = max(1.0 + c1.y * r2 + c1.z * r4 + c1.w * r6, RADIAL_DEN_EPSILON);
    let radial = num / den;

    let xy2 = 2.0 * x * y;
    let xt = c0.z * xy2 + c0.w * (r2 + 2.0 * x * x);
    let yt = c0.z * (r2 + 2.0 * y * y) + c0.w * xy2;

    let xp = c2.x * r2 + c2.y * r4;
    let yp = c2.z * r2 + c2.w * r4;

    return vec2f(x * radial + xt + xp, y * radial + yt + yp);
}

// Kannala-Brandt fisheye forward distortion.
//
// Uses only the first four coefficients (k1..k4).
fn forward_distort_fisheye(x: f32, y: f32) -> vec2f {
    let c0 = rectify_info.distortion_coefficients[0]; // k1, k2, k3, k4

    let r = sqrt(x * x + y * y);
    if r < 1e-8 {
        return vec2f(x, y);
    }

    let theta = atan(r);
    let theta2 = theta * theta;
    let theta4 = theta2 * theta2;
    let theta6 = theta4 * theta2;
    let theta8 = theta4 * theta4;

    let theta_d = theta * (1.0 + c0.x * theta2 + c0.y * theta4 + c0.z * theta6 + c0.w * theta8);
    let scale = theta_d / r;
    return vec2f(x * scale, y * scale);
}

@fragment
fn main(in: FragmentInput) -> @location(0) vec4f {
    // Output pixel center in pixel coordinates.
    let out_pixel = in.texcoord * rectify_info.output_resolution;

    let fx = rectify_info.fx_fy_cx_cy.x;
    let fy = rectify_info.fx_fy_cx_cy.y;
    let cx = rectify_info.fx_fy_cx_cy.z;
    let cy = rectify_info.fx_fy_cx_cy.w;

    // Pinhole inverse: pixel -> undistorted normalized camera coordinate.
    let nx = (out_pixel.x - cx) / fx;
    let ny = (out_pixel.y - cy) / fy;

    // Apply the configured distortion model to get the source pixel for sampling.
    var distorted = vec2f(nx, ny);
    if rectify_info.distortion_model == DISTORTION_MODEL_OPENCV_RATIONAL_POLYNOMIAL {
        distorted = forward_distort_radtan(nx, ny);
    } else if rectify_info.distortion_model == DISTORTION_MODEL_KANNALA_BRANDT {
        distorted = forward_distort_fisheye(nx, ny);
    }

    // Map distorted normalized coordinate back through K to a source pixel.
    let src_pixel_x = fx * distorted.x + cx;
    let src_pixel_y = fy * distorted.y + cy;

    // Normalize to source-texture UV space [0, 1].
    let src_size = vec2f(textureDimensions(source_texture));
    let src_uv = vec2f(src_pixel_x, src_pixel_y) / src_size;

    // Pixels whose distorted source position falls outside the source image are
    // rendered transparent. Downstream consumers (the textured-rect path) treat
    // these as image holes.
    if src_uv.x < 0.0 || src_uv.x > 1.0 || src_uv.y < 0.0 || src_uv.y > 1.0 {
        return vec4f(0.0);
    }

    return textureSampleLevel(source_texture, source_sampler, src_uv, 0.0);
}
