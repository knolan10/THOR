catalogs = {
    "ABELL2744.fits": {
        # source catalogs: ASTRODEEP
        "link": "http://www.astrodeep.eu/astrodeep-jwst-catalogs/",
        "ra_range": [3.4429, 3.6725],
        "dec_range": [-30.4607, -30.2899],
        "coverage_deg2": 0.034,
        "ebv": 0.012,                       # Schlegel 1998; high southern galactic latitude, very low dust
        "global_ra_unc_mas": 50,
        "global_dec_unc_mas": 50,
        "z_max": 20,
        "z_median": 2,
        "number_objects": 42018,
    },
    "COSMOS.fits": {
        # source catalogs: ASTRODEEP, CLAUDS, COSMOS2025
        "link": "https://cosmos2025.iap.fr/",
        "ra_range": [149.2942, 150.7861],
        "dec_range": [1.5976, 2.8102],
        "coverage_deg2": 1.81,
        "ebv": 0.018,                       # Schlegel 1998; COSMOS field
        "global_ra_unc_mas": None,
        "global_dec_unc_mas": None,
        "z_max": 20,
        "z_median": 1.2,
        "number_objects": 547492,
    },
    "DEEP23.fits": {
        # source catalogs: CLAUDS
        "link": "https://www.clauds.net/available-data",
        "color": "#17becf",                 # cyan: avoids clash with YlOrRd heatmap
        "ra_range": [350.2710, 354.1673],
        "dec_range": [-1.5791, 1.2104],
        "coverage_deg2": 10.87,
        "ebv": 0.040,                       # Schlegel 1998; DEEP2-3 field
        "global_ra_unc_mas": None,
        "global_dec_unc_mas": None,
        "z_max": 5.9900,
        "z_median": 0.8357,
        "number_objects": 1156507,
    },
    "JADESGS.fits": {
        # source catalogs: ASTRODEEP, SPECZ_LBG
        "link": "http://www.astrodeep.eu/astrodeep-jwst-catalogs/",
        "ra_range": [52.9319, 53.2987],
        "dec_range": [-27.9881, -27.6262],
        "coverage_deg2": 0.045,
        "ebv": 0.008,                       # Schlegel 1998; GOODS-South field
        "global_ra_unc_mas": 50,
        "global_dec_unc_mas": 50,
        "z_max": 20,
        "z_median": 1.975,
        "number_objects": 85470,
    },
    "XMMLSS.fits": {
        # source catalogs: ASTRODEEP, CLAUDS, SPECZ_LBG
        "link": "https://www.clauds.net/available-data",
        "ra_range": [33.8510, 37.1751],
        "dec_range": [-5.6290, -3.9996],
        "coverage_deg2": 5.4,
        "ebv": 0.025,                       # Schlegel 1998; XMM-LSS field average
        "global_ra_unc_mas": None,
        "global_dec_unc_mas": None,
        "z_max": 20,
        "z_median": 1.0168,
        "number_objects": 860160,
    },
}
