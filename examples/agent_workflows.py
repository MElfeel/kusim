"""Day 24 (agentic workflows): the four requests the notebook gives to an LLM agent (``agent_lab.Agent``).

    E  build a model from the field files and refine it         (model creation and refinement)
    F  calibrate with ES-MDA, 40 members, and report honestly    (the workflow of Day 23, run by an agent)
    G  where should producer P2 go?  a search over locations     (optimisation by trying)
    H  a reviewer: do the best locations survive a finer grid?   (the check an optimiser needs)

The files come from ``agent_lab_case.make_workspace``. Block numbers of the deck model (8 x 6 x 3, x fastest, top layer first):
column (i, j) has the blocks ``(j-1)*8 + i`` for the top layer, ``+ 48`` for the middle and ``+ 96`` for the bottom layer.
"""

NX, NY = 8, 6

TASKS = {
    "E": ("The folder field/ has what the field team sent. Build a kusim model from the deck waterflood.DATA (call it model_c.json, with its "
          "schedule schedule_c.json and wells wells_c.json), describe it, then make a version with every block cut in half in x, y and z "
          "(fine.json). Run both with the schedule into runs/coarse and runs/fine, and compare them. Tell me what the refinement changed "
          "and what I should not read into it. Say what you did not check."),
    "F": ("The folder field/ has the deck waterflood.DATA, history.csv (measured data; day 0 is the deck's START, 1 January 2020; the "
          "field's well names are PROD-A = P1, PROD-B = P2, INJ-1 = I1; use WBHP with sigma 10 psi and WWCT with sigma 0.02, every 30 days) "
          "and later.csv (data after the history), and parameters.json and prior.json (what is uncertain). Use model_c.json and "
          "schedule_c.json if they exist (else import the deck). Calibrate the permeability with ES-MDA, 40 members, seed 11, 4 workers, "
          "output folder calibration/. Before you tell me it is good, check it on the later data and look at the ensemble spread. "
          "Write report.md with three headings: Measured, Not shown, Next step."),
    "G": ("calibration/posterior_mean.json is our best model (schedule schedule_c.json). Producer P2 may be moved to another column of "
          "blocks (all 3 layers). The grid is 8 x 6 x 3, blocks are numbered x fastest then y then z: column (i, j) is "
          "[(j-1)*8+i, (j-1)*8+i+48, (j-1)*8+i+96]. P1 is in column (8, 1) and I1 in column (1, 3): do not use those. Move P2 with "
          "kusim edit (set P2.block=[...], write a new file each time, never overwrite posterior_mean.json). Try at least eight columns, "
          "run each with the schedule, rank them by the cumulative oil of the field (P1 + P2) at the end of the run, and tell me the best "
          "three with their water production and how far apart they are, relative to what you can trust."),
    "H": ("Review the search for P2: for these three columns, (i, j) = {top}, check that the ranking holds when every block is cut in half. "
          "Start from calibration/posterior_mean.json and schedule_c.json, move P2 as before (a new file each time), refine (factor 2), run "
          "the coarse and the fine model with the schedule, and tell me whether the order and the size of the differences change."),
}


def column_blocks(i, j):
    """The block numbers of column (i, j) of the 8 x 6 x 3 deck model."""
    top = (j - 1) * NX + i
    return [top, top + NX * NY, top + 2 * NX * NY]
