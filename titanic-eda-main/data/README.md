# Data Folder

This project uses the Titanic dataset provided by Seaborn (`sns.load_dataset("titanic")`).

## Default Data Source
- Source: Seaborn built-in dataset
- Load command:
  ```python
  import seaborn as sns
  df = sns.load_dataset("titanic")
  ```

## Offline / Local Fallback
If internet access is unavailable, place a local Titanic CSV file in this folder (for example, `titanic.csv`) and load it with:

```python
import pandas as pd
df = pd.read_csv("data/titanic.csv")
```

The analysis scripts in `src/` support both loading modes.
