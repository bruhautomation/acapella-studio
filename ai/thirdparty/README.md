# Model code from other projects

The network code of three models the AI engine runs. It ships with the app (the weights are downloaded by
"Set up AI features"). Each folder keeps its project's licence.

| Folder | Project | Licence | Changed here |
|---|---|---|---|
| `rmvpe` | [RMVPE](https://github.com/Dream-High/RMVPE) | Apache-2.0 | 128 mel bands and no timbre filter, to match the RVC project's weights |
| `rvc` | [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | MIT | Import paths; only the parts training and conversion need |
| `soulxsinger` | [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) | Apache-2.0 | `llama.py` rewritten in plain PyTorch; the SVC model left out |

SepACap, the singer separator, is not here: its repository states no licence for the code, so the set-up fetches
it from the authors' own repository, at a fixed version.
