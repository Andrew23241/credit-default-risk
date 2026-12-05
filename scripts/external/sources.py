"""Registry of external sources for the Track A rebuild.

Each entry is a plain dict consumed by scripts/download_external_data.py.
Only public statistical endpoints that need no account or API key.
Licence strings are the provider's stated terms at ``licence_url``; the terms
pages returned HTTP 403 to scripted access on 2026-12-05, so they were NOT
re-verified by script (see reports/external_data_audit.md, section 2).

Source folders (all NEW subfolders of data/external/):
    ilostat_cze/   ILOSTAT Czech occupational earnings + 2-digit employment
    bls_oews/      BLS OEWS May 2023 national file
    oecd_cze/      OECD regional (TL2/TL3) income + national income distribution
    macro_cze_processed/  manifest for the A3 macro files already in macro_cze/raw
"""

from __future__ import annotations

ILO_LICENCE = ("ILOSTAT data: reuse with attribution per ILO terms of use "
               "(stated by provider; not re-verified by script)")
ILO_TERMS = "https://ilostat.ilo.org/about/terms-of-use/"
OECD_LICENCE = ("OECD data: reuse with attribution per OECD terms and conditions "
                "(stated by provider; not re-verified by script)")
OECD_TERMS = "https://www.oecd.org/en/about/terms-conditions.html"
BLS_LICENCE = ("BLS data: U.S. federal government work, generally public domain "
               "(stated by provider; not re-verified by script)")
BLS_TERMS = "https://www.bls.gov/opub/copyright-information.htm"

RPLUMBER = "https://rplumber.ilo.org/data/indicator/"
RPLUMBER_DIC = "https://rplumber.ilo.org/metadata/dic/"
OECD_SDMX = "https://sdmx.oecd.org/public/rest/data/"
SDMX_CSV_LABELS = {"Accept": "application/vnd.sdmx.data+csv; charset=utf-8; labels=both"}

# All Czech OECD territorial units present in DSD_REG_ECO@DF_INC (listed from a
# full-flow download on 2026-12-05): country, 8 TL2 (NUTS-2) and 14 TL3 (NUTS-3).
CZ_REF_AREAS = ["CZE", "CZ01", "CZ02", "CZ03", "CZ04", "CZ05", "CZ06", "CZ07", "CZ08",
                "CZ010", "CZ020", "CZ031", "CZ032", "CZ041", "CZ042", "CZ051", "CZ052",
                "CZ053", "CZ063", "CZ064", "CZ071", "CZ072", "CZ080"]


def _ilo(entry, ds_id, filename, desc, token='"ref_area"', ref_area="CZE", notes=""):
    params = {"id": ds_id, "format": ".csv"}
    if ref_area:
        params["ref_area"] = ref_area
    return dict(source="ilostat_cze", entry=entry, url=RPLUMBER, params=params,
                filename=filename, description=desc, licence=ILO_LICENCE,
                licence_url=ILO_TERMS, filters={"ref_area": ref_area, "dataset": ds_id},
                validate=("csv", token), notes=notes)


def _ilo_dic(var):
    return dict(source="ilostat_cze", entry=f"dic_{var}", url=RPLUMBER_DIC,
                params={"var": var, "lang": "en", "format": ".csv"},
                filename=f"ilostat_dic_{var}.csv",
                description=f"ILOSTAT code dictionary for '{var}' (labels for codes)",
                licence=ILO_LICENCE, licence_url=ILO_TERMS, filters={"var": var},
                validate=("csv", f'"{var}"'), notes="")


SOURCES: list[dict] = [
    # --- ILOSTAT -----------------------------------------------------------
    _ilo("ear_4mth_requested", "EAR_4MTH_SEX_OCU_CUR_NB", "ilostat_EAR_4MTH_SEX_OCU_CUR_NB_CZE.csv",
         "Dataset id named in the plan (EAR_4MTH_SEX_OCU_CUR_NB). Kept so the refusal "
         "('deprecated or invalid dataset id') is on record.",
         notes="Successor per ILOSTAT table of contents: EAR_EMTA_SEX_OCU_CUR_NB_A"),
    _ilo("ear_emta_cur", "EAR_EMTA_SEX_OCU_CUR_NB_A", "ilostat_EAR_EMTA_SEX_OCU_CUR_NB_A_CZE.csv",
         "Average monthly earnings of employees by sex, occupation and currency (annual), CZE"),
    _ilo("ear_emtm_cur", "EAR_EMTM_SEX_OCU_CUR_NB_A", "ilostat_EAR_EMTM_SEX_OCU_CUR_NB_A_CZE.csv",
         "Median monthly earnings of employees by sex, occupation and currency (annual), CZE"),
    _ilo("emp_oc2", "EMP_TEMP_SEX_OC2_NB_A", "ilostat_EMP_TEMP_SEX_OC2_NB_A_CZE.csv",
         "Employment by sex and occupation, ISCO level 2 (thousands, annual), CZE. "
         "ILOSTAT publishes no 2-digit earnings for CZE; this gives 2-digit employment weights."),
    _ilo_dic("classif1"), _ilo_dic("note_indicator"), _ilo_dic("note_source"),
    _ilo_dic("obs_status"), _ilo_dic("source"),
    # --- BLS OEWS ----------------------------------------------------------
    dict(source="bls_oews", entry="oesm23nat", url="https://www.bls.gov/oes/special-requests/oesm23nat.zip",
         params={}, filename="oesm23nat.zip",
         description="BLS Occupational Employment and Wage Statistics, May 2023, national (zip with xlsx)",
         licence=BLS_LICENCE, licence_url=BLS_TERMS, filters={"release": "May 2023", "scope": "national"},
         validate=("zip", None), notes="",
         manual_instructions=(
             "If bls.gov refuses scripted access (a curl probe with this same User-Agent got "
             "HTTP 403 on 2026-12-05; the Python requests download then succeeded), do not "
             "circumvent it. To use BLS: open "
             "https://www.bls.gov/oes/tables.htm in a browser, download 'May 2023 National' "
             "(oesm23nat.zip) and save it unchanged as data/external/bls_oews/raw/oesm23nat.zip; "
             "then re-run scripts/download_external_data.py --source bls_oews (registers the file "
             "with its sha256 as status=manual) and scripts/process_occupational_wages.py "
             "(needs openpyxl to read the xlsx inside the zip).")),
    # --- OECD --------------------------------------------------------------
    dict(source="oecd_cze", entry="reg_inc_b6n",
         url=OECD_SDMX + "OECD.CFE.EDS,DSD_REG_ECO@DF_INC,/A.." + "+".join(CZ_REF_AREAS) + "..B6N....",
         params={}, headers=SDMX_CSV_LABELS, filename="oecd_REG_ECO_DF_INC_B6N_CZ.csv",
         description="OECD Regional Database: household disposable income, net (B6N), Czech country/TL2/TL3, all units/prices/years",
         licence=OECD_LICENCE, licence_url=OECD_TERMS,
         filters={"dataflow": "OECD.CFE.EDS:DSD_REG_ECO@DF_INC", "REF_AREA": "CZE + 8 TL2 + 14 TL3", "MEASURE": "B6N"},
         validate=("csv", "DATAFLOW"), notes=""),
    dict(source="oecd_cze", entry="reg_house_cost",
         url=OECD_SDMX + "OECD.CFE.EDS,DSD_REG_SOC@DF_HOUSING,/A.." + "+".join(CZ_REF_AREAS) + "..HOUSE_COST...",
         params={}, headers=SDMX_CSV_LABELS, filename="oecd_REG_SOC_HOUSE_COST_CZ.csv",
         description="OECD Regional Database: cost of housing (% of disposable income), Czech regions",
         licence=OECD_LICENCE, licence_url=OECD_TERMS,
         filters={"dataflow": "OECD.CFE.EDS:DSD_REG_SOC@DF_HOUSING", "MEASURE": "HOUSE_COST"},
         validate=("csv", "DATAFLOW"),
         notes="HOUSE_COST exists for other countries (28 countries in a 2010+ full-flow pull on 2026-12-05) but not for Czech regions"),
    dict(source="oecd_cze", entry="reg_income_ineq",
         url=OECD_SDMX + "OECD.CFE.EDS,DSD_REG_SOC@DF_INCOME_INEQ,/A.." + "+".join(CZ_REF_AREAS)
         + "..S80S20_INC_DISP+PR_INC_DISP_PL_50...",
         params={}, headers=SDMX_CSV_LABELS, filename="oecd_REG_SOC_INCOME_INEQ_CZ.csv",
         description="OECD Regional Database: S80/S20 income ratio and relative poverty rate, Czech regions",
         licence=OECD_LICENCE, licence_url=OECD_TERMS,
         filters={"dataflow": "OECD.CFE.EDS:DSD_REG_SOC@DF_INCOME_INEQ", "MEASURE": "S80S20_INC_DISP+PR_INC_DISP_PL_50"},
         validate=("csv", "DATAFLOW"),
         notes="Measures are listed in the flow's content constraint but returned NoRecordsFound for every country on 2026-12-05"),
    dict(source="oecd_cze", entry="idd_cze",
         url=OECD_SDMX + "OECD.WISE.INE,DSD_WISE_IDD@DF_IDD,/CZE.A.......",
         params={}, headers=SDMX_CSV_LABELS, filename="oecd_WISE_IDD_CZE.csv",
         description="OECD Income Distribution Database, Czechia (national): inequality, poverty, income levels",
         licence=OECD_LICENCE, licence_url=OECD_TERMS,
         filters={"dataflow": "OECD.WISE.INE:DSD_WISE_IDD@DF_IDD", "REF_AREA": "CZE"},
         validate=("csv", "DATAFLOW"),
         notes="National fallback for inequality because the regional S80/S20 and poverty series are empty"),
]
