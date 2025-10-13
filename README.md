# EL-PACA Tool 

This repository provides a full pipeline for **processing reference and query single-cell expression data**, extracting **MDA + PCA components**, training a **neural network model**, and making predictions on query data.

---

## Requirements

Before running the pipeline, make sure you have:

- **R** (with Seurat installed)
- **Python 3.8+**
- Required Python packages:
  
  ```bash
  pip install -r requirements.txt
  ```
## Training

  - Process the reference expression file.

    ```bash
    Rscript scripts/process_reference.R data/reference_expression.csv data/reference_processed.csv
    ```
    
  - Train the model
    This script performs:
      - MDA + PCA component extraction
      - Component projection
      - Neural network training with 5-fold CV
      - Saving the trained model
   
    ```bash
    python scripts/run_training.py --input_file data/reference_processed.csv --test_size 0.2 --pca_components 50
    ```
    
## Testing / Prediction

  - Process the query expression file.
    
  ``` bash
    Rscript scripts/process_query.R data/reference_expression.csv data/reference_processed.csv
  ```
  - Make prediction on processed query data.

  ``` bash
    python scripts/predict_query.py --query_file data/query_processed.csv --output_file predictions.csv
  ```

## Notes

- Ensure the **reference and query gene names** are consistent before processing.  
- Always preprocess the query file using the provided R script before prediction.  
- You can modify the number of PCA components (`--pca_components`) based on your dataset size.  
- Add the labels of cells at the end of the processed reference file if they are not present.

    


    
