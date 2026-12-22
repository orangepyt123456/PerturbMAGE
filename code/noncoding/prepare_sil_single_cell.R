read_public_rds <- function(pattern) {
  path <- Sys.glob(pattern)
  stopifnot(length(path) == 1)
  con <- gzcon(gzfile(path, "rb"))
  on.exit(close(con))
  readRDS(con)
}
expr <- read_public_rds("sil/*gene_exprs.rds.gz")
pert <- read_public_rds("sil/*pair_table.rds.gz")
d <- "sil/prepared_v1"
meta <- attr(expr,"meta.data")
rna <- attr(attr(expr,"assays")[["RNA"]],"counts")
ids <- attr(pert,"Dimnames")
rna_ids <- attr(rna,"Dimnames")
stopifnot(!anyDuplicated(ids[[2]]),setequal(ids[[2]],rownames(meta)),setequal(ids[[2]],rna_ids[[2]]))
write.table(data.frame(cell_id=rownames(meta),meta),file.path(d,"single_cell_metadata.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
write.table(data.frame(perturbation_id=ids[[1]][attr(pert,"i")+1],cell_id=ids[[2]][attr(pert,"j")+1],count=attr(pert,"x")),file.path(d,"single_cell_perturbation_assignments.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
write.table(data.frame(gene_id_or_symbol=rna_ids[[1]]),file.path(d,"single_cell_gene_index.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
cat("RNA",attr(rna,"Dim"),"perturbation",attr(pert,"Dim"),"cells aligned",nrow(meta),"\n")
