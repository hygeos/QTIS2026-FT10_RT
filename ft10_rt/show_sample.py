import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

if __name__=='__main__':

    dir_out = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/training/"

    files = [
        ("sample_nn_training_train.nc", "train"),
        ("sample_nn_training_val.nc", "val"),
        ("sample_nn_training_test.nc", "test"),
    ]

    for filename, tag in files:
        ds = xr.open_dataset(dir_out + filename)
        print(ds)
        print(f"[{tag}] computing time per sample = ", ds.attrs["computing_time"] / len(ds.isamp))

        # Histograms
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        variables = [
            ("WV", "WV"),
            ("sza", "SZA (deg)"),
            ("vza", "VZA (deg)"),
            ("aot", "AOT"),
            ("Psurf", "Psurf (hPa)"),
            ("raa", "RAA (deg)"),
        ]

        for ax, (var, label) in zip(axes.flat, variables):
            ax.hist(ds[var].values, bins=50, edgecolor="black")
            ax.set_xlabel(label)
            ax.set_ylabel("Count")
            ax.set_title(f"Histogram of {label}")

        fig.suptitle(f"Total samples: {len(ds.isamp):,}", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(f"figures_sample/histograms_{tag}.png")
        plt.show()

        if tag != "train":
            continue

        # Diffuse trans down
        fig, ax = plt.subplots(figsize=(10, 6))
        n_isamp = len(ds.isamp)
        random_isamps = np.random.choice(n_isamp, 2000, replace=False)
        for idx in random_isamps:
            ax.plot(ds.wavelength.values, ds.diffuse_trans_down.isel(isamp=idx).values, label=f"isamp={idx}")
        ax.set_xlabel("Wavelength")
        ax.set_ylabel("Diffuse Trans Down")
        plt.tight_layout()
        plt.savefig(f"figures_sample/diffuse_trans_down_{tag}.png")
        plt.show()

        # Direct trans down
        fig, ax = plt.subplots(figsize=(10, 6))
        random_isamps = np.random.choice(n_isamp, 2000, replace=False)
        for idx in random_isamps:
            ax.plot(ds.wavelength.values, ds.direct_trans_down.isel(isamp=idx).values, label=f"isamp={idx}")
        ax.set_xlabel("Wavelength")
        ax.set_ylabel("Direct Trans Down")
        plt.tight_layout()
        plt.savefig(f"figures_sample/direct_trans_down_{tag}.png")
        plt.show()

        # Spherical albedo
        fig, ax = plt.subplots(figsize=(10, 6))
        random_isamps = np.random.choice(n_isamp, 2000, replace=False)
        for idx in random_isamps:
            ax.plot(ds.wavelength.values, ds.s_alb.isel(isamp=idx).values, label=f"isamp={idx}")
        ax.set_xlabel("Wavelength")
        ax.set_ylabel("Atm. spherical albedo")
        plt.tight_layout()
        plt.savefig(f"figures_sample/salb_{tag}.png")
        plt.show()

        # Atmosphere reflectance
        fig, ax = plt.subplots(figsize=(10, 6))
        random_isamps = np.random.choice(n_isamp, 2000, replace=False)
        for idx in random_isamps:
            ax.plot(ds.wavelength.values, ds.rho_atm.isel(isamp=idx).values, label=f"isamp={idx}")
        ax.set_xlabel("Wavelength")
        ax.set_ylabel("Atm. reflectance")
        plt.tight_layout()
        plt.savefig(f"figures_sample/reflatm_{tag}.png")
        plt.show()


