from Sub_Functions.Evaluate import open_popup
from Sub_Functions.Analysis import Analysis
# from Sub_Functions.Read_data import Read_data

DB=["DB"]

for i in range(len(DB)):

    T = Analysis(DB[i])

    T.COMP_Analysis()
