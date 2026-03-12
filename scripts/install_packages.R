required_packages <- c(
  "caret",
  "klaR",
  "rpart",
  "kernlab",
  "nnet"
)

install_if_missing <- function(packages) {
  installed <- rownames(installed.packages())
  missing <- setdiff(packages, installed)

  if (length(missing) == 0L) {
    message("All required packages are already installed.")
    return(invisible(NULL))
  }

  message("Installing missing packages: ", paste(missing, collapse = ", "))
  install.packages(missing, dependencies = TRUE)
}

install_if_missing(required_packages)
