# Load necessary libraries
library(Seurat)

# Function to normalize and subset query dataset to match reference HVGs
preprocess_query_expression <- function(query_file, reference_hvg_file, output_file="query_normalized_subset.csv") {
  
  # Load query expression matrix
  query_mat <- read.csv(query_file, row.names = 1)
  colnames(query_mat) <- gsub("_", "-", colnames(query_mat))
  query_mat <- as.data.frame(t(query_mat))  # cells x genes
  
  # Normalize query data
  query_obj <- CreateSeuratObject(counts = query_mat, project = "query_data")
  query_obj <- NormalizeData(query_obj, normalization.method = "LogNormalize", scale.factor = 10000)
  norm_query <- as.data.frame(GetAssayData(query_obj))
  
  # Load reference HVGs (gene names)
  ref_hvgs <- read.csv(reference_hvg_file, header = TRUE, nrows = 0)
  ref_genes <- colnames(ref_hvgs)
  
  # Subset and reorder query genes to match reference HVGs
  intersect_genes <- intersect(ref_genes, rownames(norm_query))
  cat("Number of intersecting genes:", length(intersect_genes), "\n")
  
  norm_query_subset <- t(norm_query[intersect_genes, ])
  norm_query_subset <- norm_query_subset[, intersect_genes]  # ensure same order
  
  # Save processed query data
  write.csv(norm_query_subset, file = output_file)
  cat("Query preprocessing complete. File saved as:", output_file, "\n")
}

# Command-line arguments
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript preprocess_query.R <query_expression_file.csv> <reference_preprocessed_file.csv> [<output_file.csv>]")
}

query_file <- args[1]
reference_hvg_file <- args[2]
output_file <- ifelse(length(args) == 3, args[3], "query_normalized_subset.csv")

preprocess_query_expression(query_file, reference_hvg_file, output_file)
