#!/usr/bin/env Rscript

# Load necessary libraries
library(Seurat)

# Function to process the gene expression matrix (cells x genes) and labels
preprocess_gene_expression <- function(expression_file, output_file="normalized_top2000_genes.csv") {
  
  # Load the gene expression matrix
  exp_mat = read.csv(expression_file, row.names = 1)
  print('head of data')
  print(head(exp_mat))
  colnames(exp_mat) <- gsub("_", "-", colnames(exp_mat))
  head(exp_mat)
  
  exp_mat = as.data.frame(t(exp_mat))
  #head(exp_mat)
  
  obj = CreateSeuratObject(counts = exp_mat, project = "panc_seg")
  
  #str(obj)
  
  obj <- NormalizeData(obj, normalization.method = "LogNormalize", scale.factor = 10000)
  
  obj <- FindVariableFeatures(obj, selection.method = "vst", nfeatures = 2000)
  
  top2000 <- head(VariableFeatures(obj), 2000)

  print("top 2000 variable genes")
  
  var_genes = as.data.frame(GetAssayData(obj))[top2000,]
  print('shape of data after selecting the variable genes')
  print(dim(var_genes))
  var_genes = as.data.frame(t(var_genes))
  print('shape of data after selecting the variable genes and transpose')
  print(dim(var_genes))
  write.csv(var_genes, file = output_file)
  
  cat("Preprocessing complete. File saved as:", output_file, "\n")
}

# Get command line arguments
args <- commandArgs(trailingOnly = TRUE)

# Check if correct number of arguments are provided
if (length(args) < 1) {
  stop("Usage: Rscript preprocess_expression.R <expression_file.csv> <label_file.csv> [<output_file.csv>]")
}

# Assign arguments
expression_file <- args[1]
output_file <- ifelse(length(args) == 2, args[2], "normalized_top2000_genes.csv")

# Run the preprocessing function
preprocess_gene_expression(expression_file, output_file)
