""" Rename directories for abrs
Remove hyphens in directory names if they start with a genotype

"""
from pathlib import Path

def RJE_fix(fn):
    for d in fn.iterdir():
        # print(d)
        if d.is_dir():
            print("dir: ", d)
            if d.name.startswith("Glyt2-") or d.name.startswith("VGAT-"):
                newd = d
                if newd.name.find("-GFP"):
                    print("contains -")
                    newd = Path(str(d).replace("-GFP", "-EGFP"))
                new_name = newd.name.replace("-", "")
                new_path = d.parent / new_name
                print(f"Renaming {d} to {new_path}")
                d.rename(new_path)

tjfr_cba_subject_map = {
    "04-21-2016_ABR_P63_M_Unexposed": "T001",
    "04-22-2016_ABR_P64_M_Unexposed": "T002",
    "04-23-2018_ABR_P138_F_CBA": "T003",
    "04-23-2018_ABR_P139_M_CBA": "T004",
    "04-24-2018_ABR_P114_F1_CBA": "T005",
    "04-24-2018_ABR_P114_F2_CBA": "T006",
    "04-24-2018_ABR_P114_F3_CBA": "T007",
    "04-24-2018_ABR_P138_M_CBA": "T008",
    "04-24-2018_ABR_P89_F1_CBA": "T009",
    "04-24-2018_ABR_P89_F2_CBA": "T010",
    "04-24-2018_ABR_P89_F3_CBA": "T011",
    "04-24-2018_ABR_P89_M1_CBA": "T012",
    "04-24-2018_ABR_P89_M2_CBA": "T013",
}

# change to this format:
# CBA_F_N000_p18_NT

def TFJR_CBA_fix(fn):
    for d in fn.iterdir():
        # print(d)
        if d.is_dir():
            # print("dir: ", d)
            if d.name not in tjfr_cba_subject_map.keys():
                continue
            dparts = d.name.split("_")
            # print(dparts)
            # build new name
            new_name = "CBA"
            sex = dparts[3][0]
            aid = cba_subject_map[d.name]
            age = dparts[2].lower()
            new_name = f"{new_name}_{sex:s}_{aid:s}_{age:s}_NT_{dparts[0]:s}"
            new_path = d.parent / new_name
            print("oldname:  ", d.name, "new name: ", new_name)            
            new_name = new_name.replace("-", "")
            new_path = d.parent / new_name
            print(f"Renaming {d} to {new_path}")
            d.rename(new_path)

rx_cba_subject_map = {
    # "03-07-2008-CBA-P309-F": "R027", # P309
    # "11-16-2007-CBA19-P13-M": "R019",
    # "11-29-2007-CBA24-P13-F": "R024",  # P13
    # "11-29-2007-CBA25-P15-F": "R025",  # P15
    # "12-12-2007-CAB26-P223-F": "R026",  # P223
    "11-20-2007-CBA22-P20-F": "R022",
    "11-14-2007-CBA16-P17-M": "R016",
    "11-13-2007-CBA15-P16-F": "R015",

    # "04-24-2018_ABR_P114_F2_CBA": "T006",
    # "04-24-2018_ABR_P114_F3_CBA": "T007",
    # "04-24-2018_ABR_P138_M_CBA": "T008",
    # "04-24-2018_ABR_P89_F1_CBA": "T009",
    # "04-24-2018_ABR_P89_F2_CBA": "T010",
    # "04-24-2018_ABR_P89_F3_CBA": "T011",
    # "04-24-2018_ABR_P89_M1_CBA": "T012",
    # "04-24-2018_ABR_P89_M2_CBA": "T013",
}

# change to this format:
# CBA_F_N000_p18_NT

import re
re_date = re.compile(r"(?P<date>(\d{2})[-_]\d{2}[-_](\d{4}))-(?P<id>([CBA|CAB]{3}\d{0,2}))-(?P<age>(P[\d]{2,3}))-(?P<sex>[F|M]{1})")
def RX_CBA_fix(fn):
    for d in fn.iterdir():
        # print(d)
        if d.is_dir():
            # print("dir: ", d)
            if d.name not in rx_cba_subject_map.keys():
                continue
            rm = re_date.match(d.name)
            print("Match output: ", d.name, rm['date'], rm['id'], rm['age'], rm['sex'])
            dparts = d.name.split("_")
            # print(dparts)
            # build new name
            new_name = "CBA"
            aid = rx_cba_subject_map[d.name]

            new_name = f"{new_name}_{rm['sex']:s}_{aid:s}_{rm['age']:s}_NT_{rm['id']:s}"
            new_path = d.parent / new_name
            print("oldname:  ", d.name, "new name: ", new_name)            
            new_name = new_name.replace("-", "")
            new_path = d.parent / new_name
            print(f"Renaming {d} to {new_path}")
            d.rename(new_path)


if __name__ == "__main__":
    # RJE_fix(fn=Path("/Volumes/Pegasus_002/ManisLab_Data3/abr_data/Reggie_NIHL"))
    # TFJR_CBA_fix(fn=Path("/Volumes/Pegasus_002/ManisLab_Data3/abr_data/Tessa_CBA"))
    RX_CBA_fix(fn=Path("/Volumes/Pegasus_002/ManisLab_Data3/abr_data/Ruilis ABRs"))
