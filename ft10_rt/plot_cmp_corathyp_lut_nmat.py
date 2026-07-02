import xarray as xr

import matplotlib
matplotlib.rcParams.update({'font.size': 15})
import matplotlib.pyplot as plt

import numpy as np

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

if __name__=='__main__':

    AOT = 0.05
    # AOT = 0.80

    # READ ARTDECO LUTs
    ds_get_surfrefl_artdeco_nmat1  = xr.open_dataset("/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/test_nmat/lut_get_surfrefl_SZA67.060_Psurf1005.93_AOD%08.5f_WV02.230_nstr08_nmat1.nc"%AOT)
    print(ds_get_surfrefl_artdeco_nmat1)
    ds_get_surfrefl_artdeco_nmat3  = xr.open_dataset("/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/test_nmat/lut_get_surfrefl_SZA67.060_Psurf1005.93_AOD%08.5f_WV02.230_nstr08_nmat3.nc"%AOT)
    print(ds_get_surfrefl_artdeco_nmat3)
    
    w3 = ds_get_surfrefl_artdeco_nmat3.wavelength.values
    w1 = ds_get_surfrefl_artdeco_nmat1.wavelength.values

    fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.rho_atm.sel(vza=12.86,raa=285.0, method="nearest").values)
    y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.rho_atm.sel(vza=12.86,raa=285.0, method="nearest").values)
    ax.plot(w3, y3, label="nmat = 3")
    ax.plot(w1, y1, label="nmat = 1")
    ax.set_title("Atmospheric reflectance")
    ax.legend(loc="best")
    ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
    ax_res.set_ylabel("residual")
    ax_res.set_xlabel("wavelength ($\mu$m)")
    ax_res.legend(loc="best")
    fig.tight_layout()
    fig.savefig("figures_cmp_nmat/rhoatm_nmat_cmp_AOD%08.5f.png"%AOT)

    fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.rho_toa.sel(vza=12.86,raa=285.0, rho=1.0, method="nearest").values)
    y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.rho_toa.sel(vza=12.86,raa=285.0, rho=1.0, method="nearest").values)
    ax.plot(w3, y3, label="nmat = 3")
    ax.plot(w1, y1, label="nmat = 1")
    ax.set_title("TOA reflectance")
    ax.legend(loc="best")
    ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
    ax_res.set_ylabel("residual")
    ax_res.set_xlabel("wavelength ($\mu$m)")
    ax_res.legend(loc="best")
    fig.tight_layout()
    fig.savefig("figures_cmp_nmat/rhotoa_nmat_cmp_AOD%08.5f.png"%AOT)

    fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.s_alb.values)
    y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.s_alb.values)
    ax.plot(w3, y3, label="nmat = 3")
    ax.plot(w1, y1, label="nmat = 1")
    ax.set_title("Spherical albedo")
    ax.legend(loc="best")
    ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
    ax_res.set_ylabel("residual")
    ax_res.set_xlabel("wavelength ($\mu$m)")
    ax_res.legend(loc="best")
    fig.tight_layout()
    fig.savefig("figures_cmp_nmat/salb_nmat_cmp_AOD%08.5f.png"%AOT)

    fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.diffuse_trans_down.values)
    y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.diffuse_trans_down.values)
    ax.plot(w3, y3, label="nmat = 3")
    ax.plot(w1, y1, label="nmat = 1")
    ax.set_title("Diffuse transmission down")
    ax.legend(loc="best")
    ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
    ax_res.set_ylabel("residual")
    ax_res.set_xlabel("wavelength ($\mu$m)")
    ax_res.legend(loc="best")
    fig.tight_layout()
    fig.savefig("figures_cmp_nmat/diff-trans-down_nmat_cmp_AOD%08.5f.png"%AOT)

    fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.diffuse_trans_up.sel(vza=12.86,raa=285.0, method="nearest").values)
    y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.diffuse_trans_up.sel(vza=12.86,raa=285.0, method="nearest").values)
    ax.plot(w3, y3, label="nmat = 3")
    ax.plot(w1, y1, label="nmat = 1")
    ax.set_title("Diffuse transmission up")
    ax.legend(loc="best")
    ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
    ax_res.set_ylabel("residual")
    ax_res.set_xlabel("wavelength ($\mu$m)")
    ax_res.legend(loc="best")
    fig.tight_layout()
    fig.savefig("figures_cmp_nmat/diff-trans-up_nmat_cmp_AOD%08.5f.png"%AOT)

    for xrange in [ [0.4, 0.9],  ] :

        ds_get_surfrefl_artdeco_nmat3 = ds_get_surfrefl_artdeco_nmat3.sel(wavelength=slice(xrange[0], xrange[1])) 
        ds_get_surfrefl_artdeco_nmat1 = ds_get_surfrefl_artdeco_nmat1.sel(wavelength=slice(xrange[0], xrange[1])) 
        w3 = ds_get_surfrefl_artdeco_nmat3.wavelength.values
        w1 = ds_get_surfrefl_artdeco_nmat1.wavelength.values

        fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.s_alb.values)
        y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.s_alb.values)
        ax.plot(w3, y3, label="nmat = 3")
        ax.plot(w1, y1, label="nmat = 1")
        ax.set_title("Spherical albedo")
        ax.legend(loc="best")
        ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
        ax_res.set_ylabel("residual")
        ax_res.set_xlabel("wavelength ($\mu$m)")
        ax_res.legend(loc="best")
        fig.tight_layout()
        fig.savefig("figures_cmp_nmat/salb_nmat_cmp_AOD%08.5f_zoom_%4.2f-%4.2f.png"%(AOT, xrange[0], xrange[1]))

        fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.diffuse_trans_down.values)
        y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.diffuse_trans_down.values)
        ax.plot(w3, y3, label="nmat = 3")
        ax.plot(w1, y1, label="nmat = 1")
        ax.set_title("Diffuse transmission down")
        ax.legend(loc="best")
        ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
        ax_res.set_ylabel("residual")
        ax_res.set_xlabel("wavelength ($\mu$m)")
        ax_res.legend(loc="best")
        fig.tight_layout()
        fig.savefig("figures_cmp_nmat/diff-trans-down_nmat_cmp_AOD%08.5f_zoom_%4.2f-%4.2f.png"%(AOT, xrange[0], xrange[1]))

        fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.diffuse_trans_up.sel(vza=12.86,raa=285.0, method="nearest").values)
        y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.diffuse_trans_up.sel(vza=12.86,raa=285.0, method="nearest").values)
        ax.plot(w3, y3, label="nmat = 3")
        ax.plot(w1, y1, label="nmat = 1")
        ax.set_title("Diffuse transmission up")
        ax.legend(loc="best")
        ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
        ax_res.set_ylabel("residual")
        ax_res.set_xlabel("wavelength ($\mu$m)")
        ax_res.legend(loc="best")
        fig.tight_layout()
        fig.savefig("figures_cmp_nmat/diff-trans-up_nmat_cmp_AOD%08.5f_zoom_%4.2f-%4.2f.png"%(AOT, xrange[0], xrange[1]))

        fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.rho_toa.sel(vza=12.86,raa=285.0, rho=1.0, method="nearest").values)
        y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.rho_toa.sel(vza=12.86,raa=285.0, rho=1.0, method="nearest").values)
        ax.plot(w3, y3, label="nmat = 3")
        ax.plot(w1, y1, label="nmat = 1")
        ax.set_title("TOA reflectance")
        ax.legend(loc="best")
        ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
        ax_res.set_ylabel("residual")
        ax_res.set_xlabel("wavelength ($\mu$m)")
        ax_res.legend(loc="best")
        fig.tight_layout()
        fig.savefig("figures_cmp_nmat/rhotoa_nmat_cmp_AOD%08.5f_zoom_%4.2f-%4.2f.png"%(AOT, xrange[0], xrange[1]))

        fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        y3 = np.squeeze(ds_get_surfrefl_artdeco_nmat3.rho_atm.sel(vza=12.86,raa=285.0, method="nearest").values)
        y1 = np.squeeze(ds_get_surfrefl_artdeco_nmat1.rho_atm.sel(vza=12.86,raa=285.0, method="nearest").values)
        ax.plot(w3, y3, label="nmat = 3")
        ax.plot(w1, y1, label="nmat = 1")
        ax.set_title("Atmospheric reflectance")
        ax.legend(loc="best")
        ax_res.plot(w3, y3 - y1, color="gray", linestyle="--", label="residual (3-1)")
        ax_res.set_ylabel("residual")
        ax_res.set_xlabel("wavelength ($\mu$m)")
        ax_res.legend(loc="best")
        fig.tight_layout()
        fig.savefig("figures_cmp_nmat/rhoatm_nmat_cmp_AOD%08.5f_zoom_%4.2f-%4.2f.png"%(AOT, xrange[0], xrange[1]))
