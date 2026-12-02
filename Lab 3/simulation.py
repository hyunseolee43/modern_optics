"""Light-sheet illumination + detection PSFs for pupil stops 1, 3, 4.

For a point emitter/scatterer scanned along the detection optical axis z,
with the illumination sheet and detection focus fixed and coincident:
    h_system(x,y,z) = I_sheet(z_object) * h_detection(x,y,z)
The local light sheet is assumed uniform in x,y and Gaussian in z.
The camera integrates the detected image over its pixel area, NOT over z.
The NPZ retains image-side coordinates for compatibility with the comparison
script, and also saves explicit object-side coordinates and detection-only PSFs.
The detection ATF and in-focus OTF are unchanged by a uniform, centered sheet.
Columns in the summary figure:
1) ATF magnitude (pupil function)
2) OTF magnitude
3) Pixel-integrated PSF in the image plane (x,y) at z=0
4) Pixel-integrated PSF in the meridional plane (x,z) at y=0

Assumptions:
- wavelength = 532 nm
- Fourier / tube lens focal length = 100 mm
- stop located in the pupil plane of lens 4
- DCC3240C camera pixel pitch = 5.3 um
- aperture 4 geometry is estimated from the sketch
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from pathlib import Path

OUT = Path(__file__).resolve().parent
WAVELENGTH_MM = 532e-6
FOCAL_LENGTH_MM = 100.0
PIXEL_MM = 5.3e-3
MAGNIFICATION = 5.0
# EXAMPLE ONLY: replace with the measured intensity FWHM of your sheet at
# the bead, in OBJECT/STAGE space (not the camera plane).
LIGHT_SHEET_FWHM_UM = 2.0
# Use np.inf for a uniform-illumination / detection-only control.
N = 1024
PUPIL_SPAN_MM = 50.0
APERTURE_DIAMETER_MM = 25.0
SLIT_LENGTH_MM = 20.0
SLIT_WIDTH_MM = 0.5
INNER_OPEN_DIAMETER_4_MM = 22.5  # estimated clear aperture
DIAGONAL_STRUT_WIDTH_MM = 0.5    # estimated obstruction width
CENTER_STOP_DIAMETER_MM = 2.0
Z_MAX_UM = 150.0
NZ = 121  # 0.1 um object-space z sampling at 5x
XY_VIEW_UM = 45.0
OTF_VIEW_CY_PER_MM = 500.0

def light_sheet_intensity(z_object_um, fwhm_um):
    """Relative intensity of a Gaussian sheet; FWHM is NOT a field width."""
    if np.isnan(fwhm_um) or fwhm_um <= 0:
        raise ValueError('Light-sheet intensity FWHM must be positive (or inf).')
    return np.exp(-4.0 * np.log(2.0) * (np.asarray(z_object_um) / fwhm_um)**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sheet-fwhm-um', type=float, default=LIGHT_SHEET_FWHM_UM,
                        help='Object-space intensity FWHM; inf disables light-sheet weighting')
    parser.add_argument('--out', type=Path, default=OUT, help='Output directory')
    args = parser.parse_args()
    sheet_fwhm_um = args.sheet_fwhm_um
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    light_sheet_intensity(0.0, sheet_fwhm_um)  # validate before expensive FFTs
    step_pupil = PUPIL_SPAN_MM / N
    p = (np.arange(N) - N // 2) * step_pupil
    X, Y = np.meshgrid(p, p)
    r = np.hypot(X, Y)

    P = {}
    P[1] = (r <= APERTURE_DIAMETER_MM / 2).astype(float)
    P[3] = ((np.abs(X) <= SLIT_LENGTH_MM / 2) & (np.abs(Y) <= SLIT_WIDTH_MM / 2)).astype(float)
    P[4] = ((r <= INNER_OPEN_DIAMETER_4_MM / 2) &
            (np.abs(X + Y) / np.sqrt(2) > DIAGONAL_STRUT_WIDTH_MM / 2) &
            (r > CENTER_STOP_DIAMETER_MM / 2)).astype(float)

    # Imaging-plane coordinate sampling from the Fourier transform relation.
    step_image_mm = WAVELENGTH_MM * FOCAL_LENGTH_MM / PUPIL_SPAN_MM
    image_um = (np.arange(N) - N // 2) * step_image_mm * 1000
    nu = np.fft.fftshift(np.fft.fftfreq(N, d=step_image_mm))
    cam_window = max(1, round(PIXEL_MM / step_image_mm))
    z_um = np.linspace(-Z_MAX_UM, Z_MAX_UM, NZ)
    # Existing diffraction model uses image-side coordinates. Convert once
    # before evaluating excitation at the actual point's stage position.
    image_object_um = image_um / MAGNIFICATION
    z_object_um = z_um / MAGNIFICATION**2
    z_mm = z_um * 1e-3
    illumination_z = light_sheet_intensity(z_object_um, sheet_fwhm_um)
    if np.isfinite(sheet_fwhm_um) and sheet_fwhm_um < 4 * np.diff(z_object_um)[0]:
        print('WARNING: sheet is poorly sampled in z; increase NZ.')

    # Defocus phase in the pupil for axial displacement from paraxial image plane.
    defocus_prefactor = np.pi / (WAVELENGTH_MM * FOCAL_LENGTH_MM ** 2)
    r2 = X**2 + Y**2

    fig, axes = plt.subplots(3, 4, figsize=(18, 12), constrained_layout=True)
    metrics = []
    profile_fig, profile_axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)

    for row, k in enumerate([1, 3, 4]):
        pupil = P[k]

        # In-focus coherent field / intensity PSF.
        field0 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil)))
        psf0 = np.abs(field0) ** 2
        psf0 /= psf0.sum()
        pixel_psf0 = uniform_filter(psf0, size=cam_window, mode='constant')

        # Incoherent OTF from the ideal intensity PSF.
        otf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psf0)))
        otf /= otf[N // 2, N // 2]
        otf_mag = np.abs(otf)

        # Axial synthesis for x-z slice at y=0 using the pixel-integrated PSF.
        detection_xz = np.empty((NZ, N), dtype=np.float32)
        for iz, z in enumerate(z_mm):
            phase = np.exp(-1j * defocus_prefactor * z * r2)
            field_z = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil * phase)))
            psf_z = np.abs(field_z) ** 2
            psf_z /= psf_z.sum()
            pixel_psf_z = uniform_filter(psf_z, size=cam_window, mode='constant')
            detection_xz[iz, :] = pixel_psf_z[N // 2, :]

        # The bead is at a single z for each camera exposure, so every pixel
        # receives the same illumination multiplier. DO NOT normalize each
        # combined z plane: that would cancel the optical sectioning effect.
        # At z=0 the sheet intensity is one, so the in-focus xy PSF is unchanged.
        xz = (detection_xz * illumination_z[:, None]).astype(np.float32)
        effective_xy = pixel_psf0 * light_sheet_intensity(0.0, sheet_fwhm_um)
        peak = pixel_psf0.max()
        axp = profile_axes[row]
        axp.plot(z_object_um, illumination_z, ':', label='Illumination')
        axp.plot(z_object_um, detection_xz[:, N // 2] / peak, '--', label='Detection')
        axp.plot(z_object_um, xz[:, N // 2] / peak, label='Combined')
        axp.set(title=f'Aperture {k}', xlabel='Object z (µm)', ylabel='Relative intensity', ylim=(-0.02, 1.05))
        axp.grid(alpha=0.25)
        axp.legend()

        np.savez_compressed(
            out / f'aperture_{k}_results.npz',
            pupil=pupil.astype(np.uint8),
            atf=pupil.astype(np.float32),
            psf=psf0.astype(np.float32),
            otf=otf.astype(np.complex64),
            camera_pixel_integrated_psf=effective_xy.astype(np.float32),
            detection_camera_pixel_integrated_psf=pixel_psf0.astype(np.float32),
            detection_camera_pixel_integrated_psf_xz=detection_xz,
            illumination_intensity_z=illumination_z,
            light_sheet_fwhm_um=sheet_fwhm_um,
            magnification=MAGNIFICATION,
            model_type='gaussian_light_sheet_times_detection',
            object_xy_um=image_object_um,
            object_z_um=z_object_um,
            camera_pixel_integrated_psf_xz=xz,
            pupil_mm=p,
            image_um=image_um,
            z_um=z_um,
            frequency_cycles_per_mm=nu,
        )

        # Column 1: ATF
        ax = axes[row, 0]
        ax.imshow(
            pupil,
            origin='lower',
            cmap='gray',
            extent=[p[0], p[-1], p[0], p[-1]],
            vmin=0,
            vmax=1,
        )
        ax.set_xlim(-14, 14)
        ax.set_ylim(-14, 14)
        ax.set_title(f'Aperture {k}: |ATF|')
        ax.set_xlabel('Pupil x (mm)')
        ax.set_ylabel('Pupil y (mm)')

        # Column 2: OTF magnitude
        ax = axes[row, 1]
        ax.imshow(
            otf_mag,
            origin='lower',
            cmap='viridis',
            vmin=0,
            vmax=1,
            extent=[nu[0], nu[-1], nu[0], nu[-1]],
        )
        ax.set_xlim(-OTF_VIEW_CY_PER_MM, OTF_VIEW_CY_PER_MM)
        ax.set_ylim(-OTF_VIEW_CY_PER_MM, OTF_VIEW_CY_PER_MM)
        ax.set_title('In-focus detection |OTF|')
        ax.set_xlabel('Spatial freq x (cycles/mm)')
        ax.set_ylabel('Spatial freq y (cycles/mm)')

        # Column 3: pixel-integrated PSF at z=0 (xy plane)
        ax = axes[row, 2]
        arr_xy = effective_xy / peak
        ax.imshow(
            np.log10(np.maximum(arr_xy, 1e-5)),
            origin='lower',
            extent=[image_object_um[0], image_object_um[-1], image_object_um[0], image_object_um[-1]],
            cmap='inferno',
            vmin=-5,
            vmax=0,
        )
        ax.set_xlim(-XY_VIEW_UM / MAGNIFICATION, XY_VIEW_UM / MAGNIFICATION)
        ax.set_ylim(-XY_VIEW_UM / MAGNIFICATION, XY_VIEW_UM / MAGNIFICATION)
        ax.set_title('Combined PSF, z = 0')
        ax.set_xlabel('Object x (µm)')
        ax.set_ylabel('Object y (µm)')

        # Column 4: pixel-integrated PSF in xz plane at y=0
        ax = axes[row, 3]
        arr_xz = xz / peak
        ax.imshow(
            np.log10(np.maximum(arr_xz, 1e-5)),
            origin='lower',
            aspect='auto',
            extent=[image_object_um[0], image_object_um[-1], z_object_um[0], z_object_um[-1]],
            cmap='inferno',
            vmin=-5,
            vmax=0,
        )
        ax.set_xlim(-XY_VIEW_UM / MAGNIFICATION, XY_VIEW_UM / MAGNIFICATION)
        ax.set_ylim(z_object_um[0], z_object_um[-1])
        ax.set_title('Combined PSF, y = 0')
        ax.set_xlabel('Object x (µm)')
        ax.set_ylabel('Object/stage z (µm)')

        metrics.append((k, pupil.sum() * step_pupil ** 2, pixel_psf0.max(), xz.max()))

    fig.suptitle(f'Apertures 1, 3, 4 | λ = 532 nm | M = {MAGNIFICATION:g}× | sheet FWHM = {sheet_fwhm_um:g} µm', fontsize=16)
    fig.savefig(out / 'ATF_PSF_OTF_comparison.png', dpi=180)
    profile_fig.suptitle(f'Object-space axial response | sheet FWHM = {sheet_fwhm_um:g} µm')
    profile_fig.savefig(out / 'light_sheet_axial_profiles.png', dpi=180)
    plt.close(profile_fig)
    plt.close(fig)

    print('Light-sheet intensity FWHM (object um):', sheet_fwhm_um)
    print('Object-space z range (um):', (z_object_um[0], z_object_um[-1]))
    print('Image-plane grid step (um):', step_image_mm * 1000)
    print('Pixel integration box width (samples):', cam_window)
    print('Camera Nyquist (cycles/mm):', 1 / (2 * PIXEL_MM))
    print('Defocus range (um):', (-Z_MAX_UM, Z_MAX_UM), 'with', NZ, 'samples')
    print('Aperture, effective open pupil area (mm^2), peak pixel-integrated xy PSF, peak xz slice value')
    for item in metrics:
        print(item)


if __name__ == "__main__":
    main()
