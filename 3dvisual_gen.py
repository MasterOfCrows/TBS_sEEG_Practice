import plotly.graph_objects as gr
import pandas as pd

ecf = pd.read_csv('location', sep="\t") # Place electrode.tsv location within BIDS folder.
subj = 'subject' # Place subject
fig = gr.Figure(data=[
  gr.Scatter3d(
    x = ecf["x"],
    y = ecf["y"],
    z = ecf["z"],
    text = ecf["name"],
    mode = "markers+text",
    textposition = "top center",
    marker = dict(size=5,color="blue"),
    name = "Electrodes"
  )
])

fig.update_layout(
    scene=dict(
        xaxis_title='X (mm)',
        yaxis_title='Y (mm)',
        zaxis_title='Z (mm)',
        aspectmode='data'  # preserves real proportions
    ),
    title= f"sEEG {subj} Electrode Contact Coordinates"
)

fig.show()