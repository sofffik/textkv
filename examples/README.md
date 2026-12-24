# Examples

Install textkv first (`pip install .`), then run them from the main folder of the repository.

| Program | Shows | Needs | Time |
|---|---|---|---|
| `python examples/minimal.py` | The whole cycle on a tiny random model: profile, file, cache back. Its answers mean nothing | nothing, no download | seconds |
| `python examples/quickstart.py MODEL TEXTS LONG_TEXT QUESTION` | A real model: make the profile, store one long text, load it and ask | a model from Hugging Face, a folder of texts; a GPU in practice | minutes, most of it for the profile |
| `python examples/document_library.py MODEL PROFILE FOLDER QUESTION` | textkv in an existing question-answering script: every document is read once, later runs load its file | a model, its profile, a folder of long texts | depends on the texts |

The tests run all three on every change, the last two with a tiny model that they make themselves ([test_examples.py](../tests/test_examples.py)).
