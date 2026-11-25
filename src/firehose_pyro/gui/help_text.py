"""Help texts of the GUI, verbatim from the IDL sources.

``SECTIONS``: port of ``Utils/fire_help.pro`` (Help > Help with Sections, Help > Hot keys list).
``PREFS``: the ``x_helpwidg`` texts of the "?" buttons in ``fire_pipe_setprefs`` (``firehose.pro``).
Typos are kept as in IDL.
"""
from __future__ import annotations

BARS = "-----------------------------------------------"
_F = "fire_help"


def _section(title: str, lines: list[str]) -> str:
    return "\n".join([BARS, f"{_F}: {title}", *lines, BARS])


SECTIONS: dict[str, str] = {
    "setup": _section("'Setup' tab", [
        "  Raw Directory: Directory containing raw data files.  (Type Ctrl+d to view the current raw data directory.)",
        "  Redux Directory: Directory containing all reduced data (intermediate and final).",
        "  Observing catalog: Magellan telescope operator format.  Used to help determine and match up science "
        "object files when creating the 'firestrct' data structure.  Not required, but helps reduce time needed "
        "to edit the structure.",
    ]),
    "trace": _section("'Trace' tab", [
        "  Description:  The first task in the reduction is to locate the edges of the orders in our images.  Here "
        "we perform that task, as well as create an order mask that labels orders, masks out pixels between orders, "
        "and masks out pixels outside a certain fraction of the free spectral range.",
        "  User actions: Use the 'Browse' button to select one or more flats from your data set.  Then hit 'Trace "
        "Orders' to create the order structure which contains polynomial fits to the trace edges.",
        "  Code details: Calls fire_findslits.pro.  Outputs an order structure (containing polynomial fits to order "
        "edges) to Flat/OStr_fire_*.fits and an order mask to Flat/Orders_*.fits, where * is a range of file numbers.",
        "  ***** WARNING! *****  This code is not very robust!  Many perfectly fine looking flat fields produce bad "
        "solutions.  INSPECT YOUR SOLUTIONS.  Small deviations are fine; large deviations are not! If the solutions "
        "look bad, then use the 'Interactive' option to edit slit edges by hand.",
    ]),
    "flats": _section("'Flats' tab", [
        "  Description:  Creates internal flat and twilight flat images to account for variations between pixels, "
        "and creates a slit tilt image that encodes information about constant wavelength cuts through data images.  "
        "Because of mechanical drags caused by switching FIRE's slits when it's cryogenically cooled, these flat "
        "fields should be created every time the slit is changed.",
        "  User Actions:  Use the 'Browse' button to select the following (all mandatory):",
        "    Flat Field Files: One or more internal flat files.",
        "    Illum Flat Files: One or more sky/twilight flat files.",
        "    Slit Tilt File: One file used to determine the tilt of the slit; eg, a science file with OH sky lines "
        "burned in.",
        "    Order Mask: One order mask file created when tracing orders in the 'Trace' tab.",
        "Once the above files have been selected, hit 'Make Flat Field' to generate the flat pixel images.  Toggle "
        "the 'Interactive' button to print output to screen.",
        "  Code details:  Calls fire_makeflat.pro.  Outputs a twilight flat to Illumflat_+_*.fits, an internal pixel "
        "flat to Pixflat_*.fits, and slit tilt calibration image to piximg_flats_*.fits, where + is the slit "
        "description and * is a range of file numbers.",
    ]),
    "structure": _section("'Structure' tab", [
        "  Description: Generate, load, and/or save IDL 'firestrct' structures, which hold all relevent information "
        "regarding data processing.",
        "  User Actions: ",
        "    Structure Filename:  Type the desired name of the firestrct structure to load and/or save.",
        "    Generate Structure:  Generate a new firestrct structure from data stored in your data directory. (To "
        "print the current value of your data directory, type Ctrl+D.  To change this value, visit the 'Setup' "
        "tab.)  This reads in the headers from all data files, determines exposure types, matches flat and arc files "
        "to science objects and tellurics, matches tellurics to science objects, assigns unique IDs to all science "
        "objects, and fills in the firestrct structure with all this and other general information.  Select the "
        "Pixel Flats, Illumination Flats, and Order Masks to use when matching from their respective boxes before "
        "beginning.  Also, visit the 'Setup' tab and input your Magellan Observation Catalog to facilitate the "
        "science object identification process. (This is optional; toggle on the 'Do not use Catalog' button to "
        "generate a structure without the catalog).",
        "    Load Structure (Short cut: Ctrl+l):  Load a previously stored firestrct structure, the name of which is "
        "drawn from the 'Structure Filename' box (must be located in the current directory).",
        "    Edit (and Save) Structure:  Manually edit the current firestrct structure using firehose's built in "
        "GUI.  Saves changes upon exit.",
        "    Run script (and Save):  Runs a user-generated script which contains information on changes to make.  The "
        "script should be called 'firestrct_script.txt' and located in your current directory.  See "
        "$FIRE_DIR/Doc/help_firestrct_script.txt for documentation/an example of such a script.",
        "    Save Structure (Short cut: Ctrl+s):  Save the currently loaded structure to the name provided in the "
        "'Structure Filename' box (saved to current directory).",
        "    Pixel Flats, Illum Flats, Order Masks:  Mandatory inputs when generating a structure.  These are all "
        "created in the 'Flats' tab. ",
        "    Verbose?/Loud?:  Print out some/a lot of information when running programs.",
        "    Do not use Catalog:  Toggle on to avoid both a warning and a forced IDL stop when generating a structure "
        "without inputting a catalog.",
        "  Code details:  'Generate Structure' calls fire_mkstrct.pro.  'Edit (and Save) Structure' calls "
        "fire_editstrct.pro.  'Run Script (and Save)' calls run_firestrct_script.pro.",
    ]),
    "extract": _section("'Extract' tab", [
        "  Description:  Generates a wavelength solution and sky model for all selected science objects (and their "
        "tellurics), and finds then extracts these science objects (and tellurics).",
        "  User Actions: ",
        "    Run Pipeline (Short cut: Control+e): Generates a wavelength solution, fits a 2D sky model, finds, and "
        "extracts all chosen science obects and their tellurics.  Science objects are chosen from the 'Reduce ONLY "
        "these objects' box on the right.  Tellurics are stored in the firestrct structures for these objects, and "
        "may be edited using either the GUI associated with the 'Edit (and Save) Structure' button or a "
        "user-generated ascii file and the 'Run Script (and Save)' button in the 'Structure' tab.",
        "    Singles:  Not currently implemented.",
        "    Interactive:  Plots more intermediate data to screen than usual.",
        "    Clobber:  Generate all extraction data from scratch, even when the appropriate files already exist.",
        "    Verbose:  Print status messages to screen when running the pipeline. ",
        "  Code details: Calls fire_pipe.pro, which in turn makes calls to fire_arc.pro (which generates a "
        "wavelength solution), fire_skymodel.pro (which fits a 2D sky to the data), fire_findobj.pro (which finds "
        "the object), and fire_echextobj.pro (which extracts the object).",
    ]),
    "telluric": _section("'Telluric' tab", [
        "  Description:  Runs a telluric correction on chosen science objects.",
        "  User Actions:  ",
        "    Correct Tellurics (Short cut: Ctrl+t):  Make the telluric corrections on the science objects chosen "
        "from the tree in the 'Choose targets to calibrate tellurics' box.  Calls Xtellcor or XtellcorFinish (see "
        "'Never use Xtellcor Finish' below).",
        "    Never use Xtellcor Finish:  Usually, if a telluric calibration file already exists for a science "
        "object's telluric (usually generated for a different science exposure of the same object), then "
        "XtellcorFinish is called instead of Xtellcor, which avoids the need to re-construct the kernal.  If this "
        "button is toggled to the 'on' position, then Xtellcor is run no matter what.  This option serves as a "
        "'Clobber' feature for telluric correction.",
        "    Rebuild Telluric File Tree:  Searches through the firestrct structure to determine which science "
        "objects have been extracted, and re-generates the tree (located in the box on the right) which holds the "
        "names of these science files.",
        "  Code details:  Calls fire_telluric.pro, which is a wrapper that calls Xtellcor or XtellcorFinish.",
    ]),
    "combine": _section("'Combine' tab", [
        "  Description: Combines extracted, telluric corrected spectra from multiple exposures of the same science "
        "object into one, single exposure.",
        "  User Actions: ",
        "    Combine to 1D (Short cut: Ctrl+1): Combines the spectra previously generated for the target highlighted "
        "in the 'Choose targets to combine' box.",
        "  Code details:  Calls fire_guicombine.pro.  Outputs a flux spectrum called FSpec/#_F.fits and an error "
        "spectrum called FSpec/#_E.fits, where # is the object name.",
    ]),
    "quicklook": _section("'Quicklook' tab", [
        "  The Quicklook feature has not been implemented yet.  Sorry...",
    ]),
    "hotkeys": _section("Hot keys list", [
        "    Clear firehose output: Ctrl+Shift+c",
        "    Load firestrct: Ctrl+l",
        "    Save firestrct: Ctrl+s",
        "    Display raw data directory: Ctrl+d",
        "    Run extraction pipeline: Ctrl+e",
        "    Run telluric correction: Ctrl+t",
        "    Combine to 1D: Ctrl+1",
        "    Quit firehose: Ctrl+q",
    ]),
}

PREFS: dict[str, str] = {
    "wpix_help": "\n".join([
        " SLIT TILT MAPPING", " ",
        "The first step for extraction is to map the", "tilt of the slit in detector pixel coordinates.",
        "FIREHOSE uses OH lines to do this when possible,", "and ThAr arc spectra when the OH lines are",
        "insufficient.", " ",
        "Normally this happens in the background but if", "desired the results can be plotted up for",
        "inspection.  This is a slow process as it plots", "the 2D rectified echelle orders one by one for ",
        "each exposure.  However it is a helpful disgnostic", "if you suspect the sky subtraction is dodgy for a ",
        "particular exposure."]),
    "arc_help": "\n".join([
        "ARC LINE FITTING", " ",
        "No plots: verbal information sent to the", "   terminal but no diagnistic plots to the",
        "   screen.  QA plots are still written to", "   disk in the QA subdirectory of redux.", " ",
        "Inspect Results: This mode is the most useful", "   default.  It flashes plots of the ID ",
        "   process up but does not halt the run.", " ",
        "Interactive: This mode launches a GUI for", "   users to reidentify arc/OH lines and fit",
        "   the wavelength solution explicitly.  Very", "   time consuming.  See the Wiki/website for",
        "   documentation on running the GUI", " ",
        "SYNOPSIS", " ",
        "In normal operation, FIREHOSE derives a", "wavelength solution for each frame ",
        "automatically by cross-correlating against", "an archived template for first-guess, and ",
        "then explicitly fitting polynomicals to arc-ID", "versus wavelength pairs.", " ",
        "FIREHOSE should almost always run in automated", "wavelength mode, with the user choosing only",
        "whether to plot diagnostic information to the", "screen at runtime."]),
    "sky_help": "\n".join([
        "SKY MODEL CONSTRUCTION", " ",
        "Derive from sci frame: If this option is set, ", "   then the sky model is constructed using the ",
        "   science frame itself.  This is the default, ", "   and is best in most scenarios.", " ",
        "Use separate file: If this option is set, then", "   a separate exposure (type: SKY) taken on a ",
        "   nearby, relatively empty portion of the sky ", "   is used for the sky model instead.", " "]),
    "sky_help2": "\n".join([
        "RESETTING MATCHED SKY EXPOSURES", " ",
        "This option may be safely ignored if separate ", "   files are not used for construction of the ",
        "   sky model.  Once manually matched by the user,", "   SKY frames are stored in the firestrct array ",
        "   to spare the user from constant re-matching.  ", "   With this option, the user allows him or ",
        "   herself to rematch these frames.", " "]),
    "aps_help": "\n".join([
        "OBJECT FINDING", " ",
        "Automated: FIREHOSE finds objects on the slit", "   and determines appropriate extraction boundaries.",
        "   Pipeline flow does not stop for approval.",
        "Inspect results: Same as AUTOMATED but a sky subtracted",
        "   image is shown with the location of the aperture ",
        "   indicated.  Program flow is stopped for approval by", "   the user",
        "Interactive: A GUI is launched for the user to define",
        "   the extraction aperture explicitly.  See the Wiki/",
        "   webpage for detailed documentation."]),
}

ABOUT = ("FIRE Spectral Extractor v0.01 - Written by John Bochanski, Adam Burgasser, Mike Matejek, Rob Simcoe\n\n"
         "For more information:  simcoe@space.mit.edu")
WEBSITE = "FIRE website: https://wikis.mit.edu/confluence/display/FIRE/FIRE+Data+Reduction"
