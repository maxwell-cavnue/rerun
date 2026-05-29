//! Tests that an image logged under a `Pinhole` with lens distortion is rectified into a
//! virtual-pinhole image at draw time (the straight lines of a checkerboard bend toward the
//! image edges — the visual signature of rectifying a barrel/fisheye lens).

use re_chunk_store::RowId;
use re_log_types::{EntityPathFilter, TimePoint};
use re_sdk_types::archetypes::{Image, Pinhole};
use re_sdk_types::components::DistortionModel;
use re_test_context::TestContext;
use re_test_context::external::egui_kittest::SnapshotResults;
use re_test_viewport::TestContextExt as _;
use re_viewer_context::{RecommendedView, ViewClass as _};
use re_viewport_blueprint::ViewBlueprint;

/// A high-contrast checkerboard so the rectification warp is obvious.
fn checkerboard_image(width: usize, height: usize, squares: usize) -> Image {
    use ndarray::{Array, ShapeBuilder as _};

    let mut data = Array::<u8, _>::zeros((height, width, 3).f());
    let sq_w = width / squares;
    let sq_h = height / squares;
    for y in 0..height {
        for x in 0..width {
            let cx = (x / sq_w.max(1)) % 2;
            let cy = (y / sq_h.max(1)) % 2;
            let color: [u8; 3] = if (cx + cy) % 2 == 0 {
                [240, 240, 240]
            } else {
                [30, 30, 30]
            };
            for (channel, value) in color.iter().enumerate() {
                data[[y, x, channel]] = *value;
            }
        }
    }

    Image::from_color_model_and_tensor(re_sdk_types::datatypes::ColorModel::RGB, data)
        .expect("failed to create checkerboard image")
}

fn run_distortion_snapshot(
    name: &str,
    distortion_model: DistortionModel,
    coefficients: [f32; 12],
    snapshot_results: &mut SnapshotResults,
) {
    let mut test_context = TestContext::new_with_view_class::<re_view_spatial::SpatialView2D>();

    let width = 256;
    let height = 256;
    // Centered principal point; focal length chosen so the checkerboard fills a wide FoV
    // and the distortion is clearly visible at the edges.
    let focal = width as f32 * 0.5;
    let pinhole = Pinhole::from_focal_length_and_resolution(
        [focal, focal],
        [width as f32, height as f32],
    )
    .with_distortion_model(distortion_model)
    .with_distortion_coefficients(coefficients);

    let image = checkerboard_image(width, height, 8);

    test_context.log_entity("camera", |builder| {
        builder
            .with_archetype(RowId::new(), TimePoint::default(), &pinhole)
            .with_archetype(RowId::new(), TimePoint::default(), &image)
    });

    let view_id = test_context.setup_viewport_blueprint(|_ctx, blueprint| {
        // Root the 2D view at the camera so we look "through" the pinhole at its rectified image.
        blueprint.add_view_at_root(ViewBlueprint::new(
            re_view_spatial::SpatialView2D::identifier(),
            RecommendedView {
                origin: "camera".into(),
                query_filter: EntityPathFilter::all(),
            },
        ))
    });

    snapshot_results.add(test_context.run_view_ui_and_save_snapshot(
        view_id,
        name,
        egui::vec2(300.0, 300.0),
        None,
    ));
}

#[test]
fn test_pinhole_distorted_radtan() {
    let mut snapshot_results = SnapshotResults::new();
    // Strong barrel distortion (exaggerated for visual clarity).
    let coefficients = [
        -0.40, 0.18, 0.0, 0.0, // k1, k2, p1, p2
        0.0, 0.0, 0.0, 0.0, // k3, k4, k5, k6
        0.0, 0.0, 0.0, 0.0, // s1..s4
    ];
    run_distortion_snapshot(
        "pinhole_distorted_radtan",
        DistortionModel::OpenCvRationalPolynomial,
        coefficients,
        &mut snapshot_results,
    );
}

#[test]
fn test_pinhole_distorted_fisheye() {
    let mut snapshot_results = SnapshotResults::new();
    // Kannala-Brandt fisheye uses the first four coefficients (k1..k4).
    let coefficients = [
        -0.20, 0.05, -0.01, 0.002, // k1, k2, k3, k4
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    run_distortion_snapshot(
        "pinhole_distorted_fisheye",
        DistortionModel::KannalaBrandt,
        coefficients,
        &mut snapshot_results,
    );
}
