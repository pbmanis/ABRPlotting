from dataclasses import dataclass

# bug fixed 2026-12-10: only used by the date rule, which moved to pyabr3.readers.abr4
# from datetime import date, datetime
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import pandas as pd
import pylibrary.plotting.plothelpers as PH
import pylibrary.tools.cprint as CP
from pyabr3.readers import abr4_sample_freq, read_pn_pair
import statsmodels.api as sm
from statsmodels.formula.api import ols
import pprint
import abrplotting.abr_dataclasses as ABR_DC
from abrplotting.get_configuration import get_configuration
from abrplotting.abr_funcs import ABRFuncs
from abrplotting.catalog_abrs import CATALOG_FILE
import abrplotting.make_colormaps as make_colormaps

# bug fixed 2026-12-09: unused import; pyabr3 imports its own "src" package, which collides with ours
# import pyabr3
ABRF = ABRFuncs()

pp = pprint.PrettyPrinter(indent=4)


# bug fixed 2026-12-10: the date rule is now in pyabr3.readers.abr4 (abr4_sample_freq),
# shared with pyabr3 and abr_analyzer2, so it is kept in one place
# ABR4_SAMPLE_FREQ: float = 100000.0  # Hz, ABR4 saved rate (acquire4.m InterpFreq)
# # ABR4 runs in this period were acquired at half rate (TDT DSP circuit change) but saved as
# # 100 kHz data; confirmed by the click timing survey (data_quality_tests/click_timing.py)
# ABR4_HALF_RATE_PERIOD: tuple[date, date] = (date(2022, 1, 1), date(2025, 12, 30))
#
#
# def abr4_sample_freq(run_name: str) -> float:
#     """Return the sample rate of an ABR4 run, from the date in its name.
#
#     Parameters
#     ----------
#     run_name : str
#         run name starting with the date, e.g. "20230503-1057"
#
#     Returns
#     -------
#     float
#         sample rate in Hz: ABR4_SAMPLE_FREQ / 2 for runs dated within
#         ABR4_HALF_RATE_PERIOD (inclusive), otherwise ABR4_SAMPLE_FREQ
#     """
#     run_date: date = datetime.strptime(run_name[:8], "%Y%m%d").date()
#     if ABR4_HALF_RATE_PERIOD[0] <= run_date <= ABR4_HALF_RATE_PERIOD[1]:
#         return ABR4_SAMPLE_FREQ / 2.0
#     return ABR4_SAMPLE_FREQ


def get_ABR_Dataset(datasetname, configuration):
    """get_ABR_Dataset Read the big abr file and merge with a coding sheet,
    from Configuration['coding_file'] if it exists. The coding file is used to
    then clean up the dataset. A few columns are renamed and one is dropped to make
    things clean.
    Note we use the coding sheet as the primary in the merge, because it
    is likely to be more complete for a given experiment than the big excel sheet.

    Parameters
    ----------
    datasetname : string
        The name of the dataset (experiment) in the ABRS.xlsx file.
    configuration: dict
        configuration file for the experiment. Likely found in the project
        directory, under config/experiments.cfg

    Returns
    -------
    pandas data frame
        The merged dataframe
    """
    # (re-)read the big abr database file.
    # combine with the coding directory
    # bug fixed 2026-12-09: "ABRS.xlsx" only matched "ABRs.xlsx" on case-insensitive file systems
    # df_excel = pd.read_excel("ABRS.xlsx", sheet_name="Sheet1")
    df_excel = pd.read_excel(CATALOG_FILE, sheet_name="Sheet1")
    print("ABR_Reader: get_ABR_dataset: dataset name: ", datasetname)
    df_excel = df_excel[df_excel.Dataset == datasetname]  # reduce to just this dataset
    df_excel.reindex()
    if "Subject" not in df_excel.columns:
        for colname in ["Animal_ID", "Animal_identifier", "Animal_identifier"]:
            if colname in df_excel.columns:
                df_excel.rename({colname: "Subject"}, axis=1, inplace=True)
    df_excel.rename({"Treatment": "Group"}, axis=1, inplace=True)
    group_name = "Control"
    if configuration is not None and configuration["coding_file"] is not None:
        group_name = configuration["coding_name"]
        print("    Configuration coding file: ", configuration["coding_file"])
        coding = get_coding_data(configuration)  # read the coding file
        print("    Coding columns: ", coding.columns)
        print(coding.head(20))
        for colname in ["Animal_ID", "animal_identifier", "Animal_identifier"]:
            if colname in coding.columns:
                coding.rename({colname: "Subject"}, axis=1, inplace=True)
        if "group" in coding.columns:
            coding.rename({"group": "coding_Group"}, axis=1, inplace=True)
        coding = coding[coding[group_name].isin(configuration["group_map"].keys())]
        # print("coding groups: ", coding.Group.unique())
        temp = df_excel.merge(
            coding,
            on="Subject",
            how="inner",
        )  # set the groups based on the coding file
        # print("temp columns: ", temp.columns)
        df_excel_merge = temp
        # replace duplicate columns from the main list with the coding file version
        for col in df_excel_merge.columns:
            if col.endswith("_x"):
                df_excel_merge.drop(labels=[col], axis=1, inplace=True)
                colname = col.replace("_x", "")
                coly = colname + "_y"
                df_excel_merge.rename({coly: colname}, axis=1, inplace=True)

        def fix_group(row):
            if pd.isnull(row.Group):
                row.Group = "Control"
            return row

        df_excel_merge = df_excel_merge.apply(fix_group, axis=1)
        # print("Groups: ", df_excel_merge.Group.unique())
        # print(df_excel_merge.columns)

        # print("df excel merge head: \n", df_excel_merge.head(20))
    else:
        df_excel_merge = df_excel
        print(f"No coding, setting {group_name:s} to 'Control")
        df_excel_merge[group_name] = "Control"
    # print('dfexcelmerge columns: ', df_excel_merge.columns)
    if group_name + "_x" in df_excel_merge.columns:
        df_excel_merge.drop(labels=[group_name + "_x"], axis=1, inplace=True)
    # take the strain ONLY from the config file.
    if "Strain_x" in df_excel_merge.columns and "Strain_y" in df_excel_merge.columns:
        df_excel_merge.drop(labels=["Strain_x"], axis=1, inplace=True)
        df_excel_merge.rename({"Strain_y": "Strain"}, axis=1, inplace=True)
    df_excel_merge.rename({group_name + "_y": "Group"}, axis=1, inplace=True)
    df_excel_merge.dropna(subset=["Subject"], inplace=True)

    # print('data directories: ', df_excel.DataDirectory.unique())
    # print("merge uniques: ", df_excel_merge.DataDirectory.unique())
    # print("original: ", not df_excel.DataDirectory.isnull().all())
    # if df_excel_merge.DataDirectory.isnull().all() and not df_excel.DataDirectory.isnull().all():

    #     df_excel_merge.DataDirectory = df_excel.DataDirectory
    # if 'DataDirectory_x' in df_excel_merge.columns:
    #     ddir = df_excel_merge.DataDirectory
    #     print(ddir.isnull.all())
    #     print(pd.isnull(ddir))
    #     if df_excel_merge.DataDirectory_x.isnull.all():
    #         print('all null')
    #         df_excel_merge.drop(labels=['DataDirectory_x'], axis=1, inplace=True)
    #     print('data directories _x: ', df_excel_merge.DataDirectory_x.unique())
    #     df_excel_merge.rename({'DataDirectory_x': 'DataDirectory'}, axis=1, inplace=True)
    # print(df_excel_merge.columns)
    # print("after the merge, datadirectories is: ", df_excel_merge.DataDirectory)
    df_excel_merge.to_excel(f"ABR_{datasetname:s}.xlsx", sheet_name="Sheet1")
    # print("after merge: df_excel_merge dd: ", df_excel_merge.DataDirectory.unique())
    # print("after merge subjects: ", df_excel_merge.Subject.unique())

    return df_excel_merge


# read the Coding file, which contains information about the ABR dates,
# group assignments, etc.
def get_coding_data(configuration):
    CP.cprint("c", "    ABR_Reader: Getting Coding Data")
    assert "databasepath" in configuration.keys()
    # print("     database Path: ", configuration["databasepath"])
    coding_file = Path(
        configuration["databasepath"], configuration["directory"], configuration["coding_file"]
    )
    if not coding_file.is_file():
        raise ValueError(f"Could not find coding file: {coding_file!s}")
    coding = pd.read_excel(coding_file, sheet_name=configuration["coding_sheet"])
    # print(f"Read coding file: ", coding_file)
    coding.rename(columns={"Animal_ID": "Subject"}, inplace=True)
    if "genotype" not in coding.columns:
        coding["genotype"] = ""
    return coding


def match_strain(row):
    CP.cprint("c", f"row.Strain: {row.Strain!s}, row.Strain_y: {row.Strain_y!s}")
    print(type(row.Strain))
    if row.Strain != row.Strain_y:
        if isinstance(row.Strain, float):
            row.Strain = row.Strain_y
            exit()
            return row
        elif pd.isnull(row.Strain) and pd.isnull(row.Strain_y):
            print("    ABR_Reader: Strain is NaN, both Strain and Strain_y are NaN")
            print(row)
            exit()
        elif pd.isnull(row.Strain) or row.Strain == np.nan:
            row.Strain = row.Strain_y
            if row.Strain == np.nan or pd.isnull(row.Strain) or row.Strain == "nan":
                exit()
            return row
    return row


class ABR_Reader:
    """
    Read an a single ABR data set from either the text files,
    or the hdf file.
    Provides functions to plot the traces.
    """

    def __init__(self):
        self.datapath = None
        self.datasetname = None
        self.abr_dataframe = None
        self.info = None
        self.subject = None
        self.group = "Control"
        self.Strain = "ND"
        self.sample_freq = None
        self.lpf = 3000
        self.hpf = 300
        self.invert = False

    def setup(
        self,
        datapath: Union[Path, str],
        configuration: dict,
        datasetname: str = "",
        mode: str = "clicks",
        info: object = ABR_DC.ABR_Data,
        abr_dataframe: pd.DataFrame = None,
        subject: str = "",
        strain: str = "",
        age: str = "",
        sex: str = "",
        group: str = "",
        genotype: str = "",
    ):
        """
        Parameters
        ----------
        datapath : str
            Path to the datasets. The data sets are expected to be collected
            under this path into individual directories, each with the results
            of the ABR runs for one subject.
        mode : string ('clicks' or 'tones')
            Specify type of data in the data set
        info : dict
            Dictionary with the following keys:
                invert : boolean (default : False)
                    Changes sign of waveform if True
                minlat : float (default 0.75)
                    minimum latency for event detection
                term : float (default '\r')
                    line terminator (may change if the data has been read by an
                    editor or is on a windows vs. mac vs linux system)
        """

        self.error = False
        # Set some default parameters for the data and analyses
        self.datapath = Path(datapath)
        self.datasetname = datasetname
        self.abr_dataframe = abr_dataframe
        self.info = info
        self.subject = subject
        self.group = group
        self.age = age
        self.sex = sex
        self.genotype = genotype
        self.Strain = strain
        CP.cprint("c", f"ABR Incoming strain: {strain:s}")
        if pd.isnull(strain):
            raise ValueError("Strain is NaN")

        if self.subject is None:
            CP.cprint("r", f"Subject field is empty, cannot select data")
            raise ValueError()
            # self.subject = "NoID"
            # datadir = self.abr_subject.DataDirectory.values[0]
            # if pd.isnull(datadir):
            # CP.cprint("r", f"Datadir is empty for subject {self.subject} in dataframe:\n{self.abr_subject!s} ")
            # return None

        # reduce incoming dataframe to the current subject
        else:
            CP.cprint("c", f"    ABR_Reader: Subject is: {self.subject:s}")
            self.abr_subject = self.abr_dataframe[self.abr_dataframe.Subject == self.subject]

            self.datadir = self.abr_subject.DataDirectory.values[0]
            print(
                f"Unique data directories for this subject: {self.abr_subject.DataDirectory.unique()!s}"
            )
            if "Group" in self.abr_subject.columns:
                self.group = self.abr_subject.Group.values[0]
            else:
                self.group = "Unidentified"
            if "SPL" in self.abr_subject.columns:
                self.SPL = self.abr_subject.SPL.values[0]
            else:
                self.SPL = 0.0
            print("    Original strain: ", self.Strain)
            # print(self.abr_subject.columns)
            # print(self.abr_subject.Strain_y)
            # if "Strain" in self.abr_subject.columns:
            #     self.Strain = self.abr_subject.Strain.values[0]
            # print("strain is: ", self.Strain)
            # self.abr_subject.apply(match_strain, axis=1)

            dset = self.abr_subject.Dataset.values[0]

            def set_dataset(row, datasetname):
                row.Dataset = datasetname

            if pd.isnull(dset):
                self.abr_subject.apply(
                    set_dataset, axis=1, datasetname=self.datasetname
                )  # self.abr_subject.loc["Dataset"] = self.datasetname
            print(f"    abr_reader.setup: has Datadir:  {self.datadir!s}")
            if pd.isnull(self.datadir) or len(self.datadir) == 0:
                CP.cprint(
                    "r",
                    f"Datadir is empty for subject {self.subject} in dataframe:\n{self.abr_subject!s} ",
                )
                CP.cprint(
                    "r",
                    f"    Likely cause is no ABR was found for this subject in the ABRs database",
                )
                print("subjects in the database: ")
                print(self.abr_subject.Subject.unique())
                self.error = True
                return

        CP.cprint("c", f"    ABR_Reader: datasetname = {self.datasetname!s}")
        self.coding = None  # coding data frame, if it exists.
        if configuration is not None and configuration["coding_file"] is not None:
            coding = get_coding_data(configuration)
            self.coding = coding[coding.Subject == self.subject]

        if self.info.sample_freq is not None:
            self.sample_freq = self.info.sample_freq  # Hz
        else:
            # bug fixed 2026-12-09: ABR4 saves data interpolated to 100 kHz (acquire4.m InterpFreq);
            # 50 kHz doubled all latencies and filter cutoffs
            # self.sample_freq = 100000.0/2.0
            self.sample_freq = 100000.0
        print("Sample freq: ", self.sample_freq)
        self.sample_rate = (
            1.0 / self.sample_freq
        )  # standard interpolated sample rate for matlab abr program: 10 microsecnds
        if self.info.spec_bandpass is not None:
            self.spec_bandpass = info.spec_bandpass
        else:
            self.spec_bandpass = [800.0, 1200.0]
        if info.showdots:  # turn off dot plotting.
            self.show_dots = info.showdots
        else:
            self.show_dots = True

        self.dev = 3.0  # should put this in the table
        # bug fixed 2026-12-10: the default band is 300-3000 Hz (as in __init__ and the
        # experiments' ABR_settings); 500-2500 Hz overrode it here
        # self.hpf = 500.0
        # self.lpf = 2500.0  # filter frequencies, Hz
        self.hpf = 300.0
        self.lpf = 3000.0  # filter frequencies, Hz
        self.mode = mode
        self.info = info
        self.clickdata = {}
        self.tonemapdata = {}
        self.color_map, self.freq_colormap = make_colormaps.make_spl_freq_colormap()
        # if self.subject is None:
        #     CP.cprint("r", f"Subject field is empty, cannot select data")
        #     return None
        self.term = self.info.term
        self.minlat = self.info.minlat
        self.invert = (
            self.info.invert
        )  # data flip... depends on "active" lead connection to vertex (false) or ear (true).
        # select the subject from the dataframe

        self.characterize_abr_datafiles(self.datadir)

        # build color map where each SPL is a color (cycles over 12 levels)
        self.max_colors = 25
        bounds = np.linspace(0, 120, self.max_colors)  # 0 to 120 db inclusive, 5 db steps
        color_labels = np.unique(bounds)
        self.color_map = ABRF.makeColorMap(self.max_colors, color_labels)
        color_labels2 = list(range(self.max_colors))
        self.summary_color_map = ABRF.makeColorMap(
            self.max_colors, list(range(self.max_colors))
        )  # make a default map, but overwrite for true number of datasets
        self.psdIOPlot = False
        self.superIOLabels = []
        return

    def print(self):
        """print some subject information"""
        print(f"Subject: {self.subject:s}")
        print(f"Group: {self.group!s}")
        print(f"Strain: {self.Strain!s}")
        print(f"Sample Frequency: {self.sample_freq:.2f} Hz")
        print("=" * 80)

    def characterize_abr_datafiles(
        self, directory, datapath=None, codefile=None, configuration=None
    ):
        """
        Look at the directory in datapath, and determine what datasets are
        present. A dataset consists of at least 3 files: yyyymmdd-HHMM-SPL.txt :
        the SPL levels in a given run, with year, month day hour and minute
        yyyymmdd-HHMM-{n,p}-[freq].txt : hold waveform data for a series of SPL
        levels
            For clicks, just click polarity - holds waveforms from the run
            typically there will be both an n and a p file because we use
            alternating polarities. For tones, there is also a number indicating
            the tone pip frequency used.

        The runs are stored in separate dictionaries for the click and tone map
        runs, including their SPL levels (and for tone maps, frequencies).

        If the data is pyabr3 generated, then it is stored in a subdirectory named
        "Click", but the files are individual reuns with a ".p" extension,
        and there will be no file xxxxxxxx-xxxx-SPL.txt.
        In this case we read with the pyabr3 reader instead, and get the data into
        a format we can use here.

        Parameters
        ----------
        codefile

        Returns
        -------
        Nothing
        """

        print("datapath: ", self.datapath)
        print(datapath)
        if self.datapath is None:
            if datapath is not None:
                self.datapath = Path(datapath)
            else:
                raise ValueError("ABR_Reader.characterize_abr_datafiles: No datapath provided")
        print("datapath: ", self.datapath)
        print("directory: ", directory)
        # x = ABRF.get_matlab()
        self.spls = ABRF.getSPLs(Path(self.datapath, directory, "Click"))
        self.freqs = ABRF.getFreqs(Path(self.datapath, directory))
        print("spls: ", self.spls)
        # A click run will consist of an SPL, n and p file, but NO additional files (well, maybe a .mat file).
        self.clicks = {}
        for s in self.spls.keys():
            if s not in list(self.freqs.keys()):  # skip SPL files associated with a tone map
                self.clicks[s] = self.spls[s]
        print("clicks: ", self.clicks)
        # inspect the directory and get a listing of all the tone and click maps
        # that can be found.
        self.tonemaps = {}
        for i, f in enumerate(list(self.freqs.keys())):
            self.tonemaps[f] = {
                "stimtype": "tonepip",
                "Freqs": self.freqs[f],
                "SPLs": self.spls[f[:13]],
                "datadir": self.datadir,
                "Subject": self.subject,
                "group": self.group,
                "Strain": self.Strain,
                "SPL": self.spls,  # self.SPL,
            }

        self.clickmaps = {}
        for i, s in enumerate(list(self.clicks.keys())):
            self.clickmaps[s] = {
                "stimtype": "click",
                "SPLs": self.spls[s],
                "Subject": self.subject,
                "datadir": self.datadir,
                "group": self.group,
                "Strain": self.Strain,
                "SPL": self.spls,  # self.SPL,
            }
            # if self.mode == "clicks":
            #     if self.abr_dataframe is not None:
            #         mouseinfo = self.subject
            #         codefile.find_clickrun(s)
            #         if mouseinfo is not None:
            #             self.clickmaps[s]["subject"] = mouseinfo
            #     else:
            #         print("        ", self.clickmaps[s], "NO Mouse ID: ")

    def adjustSelection(self, select, tone=False):
        """Clean up the list of files that will be processed.

        Parameters
        ----------
        select : list
            list of recordings
        tone : bool, optional
            Determine whether also dealing with tone files.
            By default False

        Returns
        -------
        select (list),
        Freqs (list)

        """
        CP.cprint("c", f"    ABR_Reader: adjustSelection: {select!s}")
        freqs = []
        if select is None or len(select) == 0:
            return select, freqs
        for i, s in enumerate(select):
            if s is None:
                continue
            if tone:
                for tm in self.tonemaps.keys():
                    for f in self.tonemaps[tm]["Freqs"]:
                        if f not in freqs:
                            freqs.append(f)
        return select, freqs

    def read_dataset(
        self,
        datapath: Union[Path, str],  # path to the data (.txt files are in this directory)
        datatype: str = "click",
        fnamepos: str = "",
        fnameneg: str = "",
        lineterm="\r",
    ):
        """
        Read a dataset, combining the positive and negative recordings,
        which are stored in separate files on disk. The waveforms are averaged
        which helps to minimize the CAP contribution.
        The waveforms are then bandpass filtered to remove the low frequency
        "rumble" and excess high-frequency noise.

        Parameters
        ----------
        fnamepos : str
             name of the positive (condensation) file
        fnameneg : str
            name of the negative (rarefaction) file
        lineterm: str
            line terminator used for this file set

        Returns
        -------
        waveform
            Waveform, as a nxm array, where n is the number of intensities,
            and m is the length of each waveform
        timebase

        """
        # handle missing files.
        # bug fixed 2026-12-09: the rate depends on the run date (see abr4_sample_freq), so it is
        # set for every run unless the dataset gives sample_freq
        # if self.sample_freq is None:
        #     # bug fixed 2026-12-09: ABR4 saves data interpolated to 100 kHz (acquire4.m InterpFreq)
        #     # self.sample_freq = 100000.0/2.0
        #     self.sample_freq = 100000.0
        if self.info is not None and self.info.sample_freq is not None:
            self.sample_freq = self.info.sample_freq
        else:
            self.sample_freq = abr4_sample_freq(fnamepos[:13])
        self.sample_rate = 1.0 / self.sample_freq

        pos_file = Path(datapath, fnamepos)
        neg_file = Path(datapath, fnameneg)
        if not pos_file.is_file():
            CP.cprint("r", f"    ABR_Reader.read_dataset: Did not find pos file: {pos_file!s}")
            return None, None
        if not neg_file.is_file():
            CP.cprint("r", f"    ABR_Reader.read_dataset: Did not find neg file: {pos_file!s}")
            return None, None
        CP.cprint("c", f"    ABR_Reader.read_dataset: Reading from: {pos_file!s}")
        if datatype == "click":
            spllist = self.clickmaps[fnamepos[:13]]["SPLs"]
        else:
            spllist = self.tonemaps[fnamepos[:13]]["SPLs"]
        # bug fixed 2026-12-09: read with pyabr3.readers.read_pn_pair, which replaces a NaN
        # last sample (otherwise filtfilt turns the whole trace into NaN); rows stay in file
        # column order, as before
        # cnames = [f"{spl:.1f}" for i, spl in enumerate(spllist)]
        # posf = pd.io.parsers.read_csv(
        #     pos_file,
        #     sep=r"[\t ]+",
        #     lineterminator=r"[\r\n]+",  # lineterm,
        #     skip_blank_lines=True,
        #     header=None,
        #     names=cnames,
        #     engine="python",
        # )
        # negf = pd.io.parsers.read_csv(
        #     neg_file,
        #     sep=r"[\t ]+",
        #     lineterminator=r"[\r\n]+",
        #     skip_blank_lines=True,
        #     header=None,
        #     names=cnames,
        #     engine="python",
        # )
        # npoints = len(posf[cnames[0]])
        pn_waves: np.ndarray = read_pn_pair(pos_file, neg_file, spllist)
        npoints = pn_waves.shape[1]
        # bug fixed 2026-12-15: linspace made each step npoints/(npoints-1) x 1/fs (about
        # 3 us too long by 25 ms); the time base is exactly one sample per 1/fs
        # tb = np.linspace(0, npoints * (1./self.sample_freq) * 1000.0, npoints)
        tb = np.arange(npoints) * (1000.0 / self.sample_freq)
        if np.max(tb) > 25.0:
            u = np.where(tb < 25.0)
            tb = tb[u]
        npoints = tb.shape[0]

        # waves = np.zeros((len(posf.columns), npoints))
        #
        # for i, cn in enumerate(posf.columns):
        #     waves[i, :] = (posf[cn][:npoints] + negf[cn][:npoints]) / 2.0
        waves = pn_waves[:, :npoints]

        for i in range(waves.shape[0]):
            # waves[i, -1] = waves[i, -2]  # remove nan from end of waveform...
            # bug fixed 2026-12-15: the traces could not be read unfiltered (ABRA's filter
            # switch, abra_filter False, sets lpf and hpf to None)
            # waves[i, :] = ABRF.filter(
            #     waves[i, :], 4, self.lpf, self.hpf, samplefreq=self.sample_freq
            # )
            if self.lpf is not None or self.hpf is not None:
                waves[i, :] = ABRF.filter(
                    waves[i, :], 4, self.lpf, self.hpf, samplefreq=self.sample_freq
                )
            if self.invert:
                waves[i, :] = -waves[i, :]

        return waves, tb

    def get_combineddata(
        self, datasetname, datadir, dataset, freq=None, lineterm="\r"
    ) -> Tuple[np.array, np.array]:
        """
        Read the data sets and combine the p (condensation) and n
        (rarefaction) data sets for alternating polarity stimuli.

        Parameters
        ----------
        datasetname : str
            yyyymmdddd-time format for start of dataset name
        dataset : dict
            dictionary for the dataset that identifies the stimulus type, the
            SPLs in the dataset, and the frequency if the dataset is a tone pip
            run
        freq : float (default: None)
            for tone maps, the specific frequency intensity series to return

        lineterm: str (default: '\r')
            line terminator for this dataset

        Returns
        -------
        waves : numpy array
            Waveforms, as a nxm array, where n is the number of intensities, and
            m is the length of each waveform
        tb: numpy array for the time base

        """
        waves = None
        tb = None
        if dataset["stimtype"] == "click":
            fnamepos = datasetname + "-p.txt"
            fnameneg = datasetname + "-n.txt"
            datap = Path(self.datapath, datadir, "Click")
            try:
                waves, tb = self.read_dataset(
                    datap,
                    datatype="click",
                    fnamepos=fnamepos,
                    fnameneg=fnameneg,
                    lineterm=lineterm,
                )
            except ValueError:
                CP.cprint(
                    "r", f"ABR_Reader.get_combineddata: Failed on datasetname: {datasetname!s}"
                )
                CP.cprint("r", f"ABR_Reader.get_combineddata:      with dataset: {dataset!s}")
                raise ValueError("ABR_Reader.get_combineddata: Failed to read click data.")
        elif dataset["stimtype"] == "tonepip":
            fnamepos = datasetname + "-p-%.3f.txt" % freq
            fnameneg = datasetname + "-n-%.3f.txt" % freq
            datap = Path(self.datapath, datadir)
            waves, tb = self.read_dataset(
                datap, datatype="tonepip", fnamepos=fnamepos, fnameneg=fnameneg, lineterm=lineterm
            )
            return waves, tb
        else:
            CP.cprint(
                "r", f"ABR_Reader.read_dataset: Unknown stimulus type: {dataset['stimtype']!s}"
            )
            raise ValueError("Unknown stimulus type in dataset. Cannot process.")

        return waves, tb

    def getClickData(
        self, select: list, directory: Union[Path, str] = None, configuration: dict = None
    ):
        """
        Gets the click data for the current selection The resulting data is held
        in a dictionary structured as {mapidentity: dict of {waves, time, spls
        and optional marker}

        Parameters
        ----------
        select : which data to select
        directory : str
            The directory of the data (used to set marker style)

        """
        select, _ = self.adjustSelection(select)
        # get data for clicks and plot all on one plot
        self.clickdata = {}
        # print("select: ", select)
        print("Clickmap keys: ", self.clickmaps.keys())
        markerstyle, group = ABRF.getMarkerStyle(directory=directory, markers=self.info.markers)
        for i, s in enumerate(select):
            # print("Working on run: ", s)
            print("clickmaps: ", self.clickmaps[s])
            waves, tb = self.get_combineddata(
                datasetname=s, datadir=self.datadir, dataset=self.clickmaps[s], lineterm=self.term
            )
            if waves is None:
                CP.cprint(
                    "r", f"ABR_Reader.getClickData: Malformed data set for run {s:s}. Continuing"
                )
                continue
            waves = waves[::-1]  # reverse order to match spls

            spls = self.clickmaps[s]["SPLs"]  # get spls
            if configuration is not None and "plot_symbols" in configuration.keys():
                print("clickmap group: ", self.clickmaps[s]["group"])
                markerstyle = "o"
                if self.clickmaps[s]["group"] is not None:
                    markerstyle = configuration["plot_symbols"][self.clickmaps[s]["group"]]
                else:
                    markerstyle = "o"
            self.clickdata[s] = {
                "waves": waves,
                "timebase": tb,
                "spls": spls,
                "marker": markerstyle,
                "group": self.clickmaps[s]["group"],
                "Strain": self.clickmaps[s]["Strain"],
                "Subject": self.clickmaps[s]["Subject"],
                "SPL": self.clickmaps[s]["SPL"],
            }
            # print("Populated clickdata: ", self.clickdata[s])

    def getToneData(self, select, directory: str = ""):
        """
        Gets the tone map data for the current selection The resulting data is
        held in a dictionary structured as {mapidentity: dict of frequencies}
        Where each dictoffrequencies holds a dict of {waves, time, spls and
        optional marker}

        select will be the path to the main holding directory

        """
        self.tonemapdata = {}
        # if not isinstance(select, list):
        #     select = [select]

        select, freqs = self.adjustSelection(select, tone=True)
        # convert select to make life easier
        # select list should have lists of strings ['0124', '0244'] or Nones...
        markerstyle, group = ABRF.getMarkerStyle(directory=directory, markers=self.info.markers)
        # iterate through the files in the directory, looking for tone maps
        for i, s in enumerate(select):
            freqs = []

            for f in self.tonemaps[s]["Freqs"]:
                if f not in freqs:
                    freqs.append(f)
            freqs.sort()
            if len(freqs) == 0:  # check of no tone pip ABR data in this directory
                continue
            # now we can build the tonemapdata
            self.tonemapdata[s] = {}
            for fr in self.tonemaps[s]["Freqs"]:
                waves, tb = self.get_combineddata(
                    datasetname=s,
                    datadir=self.datadir,
                    dataset=self.tonemaps[s],
                    freq=fr,
                    lineterm=self.term,
                )
                if waves is None:
                    CP.cprint(
                        f"rABR_Reader.getToneData: Malformed data set for run {s:s}. Continuing"
                    )
                    continue

                spls = self.tonemaps[s]["SPLs"]
                self.tonemapdata[s][fr] = {
                    "waves": waves,
                    "timebase": tb,
                    "spls": spls,
                    "marker": markerstyle,
                    "group": group,
                    "Subject": self.subject,
                    "SPL": self.SPL,
                }
