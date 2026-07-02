import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

if __name__=='__main__':

    dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/training/"

    ds  = xr.open_dataset(dir_out+"sample_nn_training.nc")
    print(ds)
    print("computing time per sample = ", ds.attrs["computing_time"]/len(ds.isamp) )

    exit()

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

    plt.tight_layout()
    plt.savefig("figures_sample/histograms.png")
    plt.show()


    fig, ax = plt.subplots(figsize=(10, 6))
    n_isamp = len(ds.isamp)
    random_isamps = np.random.choice(n_isamp, 2000, replace=False)
    for idx in random_isamps:
        ax.plot(ds.wavelength.values, ds.diffuse_trans_down.isel(isamp=idx).values, label=f"isamp={idx}")
    ax.set_xlabel("Wavelength")
    ax.set_ylabel("Diffuse Trans Down")
    # ax.legend()
    plt.tight_layout()
    plt.savefig("figures_sample/diffuse_trans_down.png")
    plt.show()


    fig, ax = plt.subplots(figsize=(10, 6))
    # n_isamp = len(ds.isamp)
    # random_isamps = np.random.choice(n_isamp, 2000, replace=False)
    for idx in random_isamps:
        ax.plot(ds.wavelength.values, ds.s_alb.isel(isamp=idx).values, label=f"isamp={idx}")
    ax.set_xlabel("Wavelength")
    ax.set_ylabel("Atm. spherical albedo")    
    # ax.legend()
    plt.tight_layout()
    plt.savefig("figures_sample/salb.png")
    plt.show()


