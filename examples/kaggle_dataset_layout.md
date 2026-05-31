# Kaggle dataset layout

Supported:

```text
/kaggle/input/my-model/model.Q4_K_M.gguf
/kaggle/input/my-model/mmproj-model-f16.gguf
```

Main model resolver excludes filenames containing `mmproj`. MMProj resolver prefers files containing `mmproj`.
