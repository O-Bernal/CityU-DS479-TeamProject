required_packages <- c(
  "caret",
  "klaR",
  "rpart",
  "kernlab",
  "nnet"
)

missing_packages <- setdiff(required_packages, rownames(installed.packages()))

if (length(missing_packages) > 0L) {
  stop(
    paste(
      "Missing required packages:",
      paste(missing_packages, collapse = ", "),
      "\nRun source('scripts/install_packages.R') first."
    ),
    call. = FALSE
  )
}

suppressPackageStartupMessages({
  library(caret)
  library(klaR)
  library(rpart)
  library(kernlab)
  library(nnet)
})

project_seed <- 479L
train_fraction <- 0.70
cv_folds <- 5L
data_url <- paste0(
  "https://archive.ics.uci.edu/ml/machine-learning-databases/",
  "letter-recognition/letter-recognition.data"
)
raw_data_path <- file.path("data", "raw", "letter-recognition.data")
results_dir <- "results"
confusion_dir <- file.path(results_dir, "confusion_matrices")

feature_names <- c(
  "x_box", "y_box", "width", "high",
  "onpix", "x_bar", "y_bar", "x2bar",
  "y2bar", "xybar", "x2ybr", "xy2br",
  "x_ege", "xegvy", "y_ege", "yegvx"
)
column_names <- c("letter", feature_names)

ensure_directories <- function() {
  dirs <- c(dirname(raw_data_path), results_dir, confusion_dir)

  for (dir_path in dirs) {
    if (!dir.exists(dir_path)) {
      dir.create(dir_path, recursive = TRUE, showWarnings = FALSE)
    }
  }
}

download_dataset_if_needed <- function(url, destination) {
  if (file.exists(destination)) {
    message("Using cached dataset: ", destination)
    return(invisible(destination))
  }

  message("Downloading dataset from UCI...")

  tryCatch(
    {
      download.file(url, destfile = destination, mode = "wb", quiet = TRUE)
    },
    error = function(error) {
      stop(
        paste(
          "Failed to download the dataset.",
          "If you are offline, manually place the UCI data file at",
          shQuote(destination),
          "and rerun the script.",
          "\nOriginal error:",
          conditionMessage(error)
        ),
        call. = FALSE
      )
    }
  )

  invisible(destination)
}

load_letter_data <- function(path) {
  letter_data <- read.csv(
    file = path,
    header = FALSE,
    col.names = column_names,
    stringsAsFactors = FALSE
  )

  letter_data$letter <- factor(letter_data$letter, levels = LETTERS)

  for (feature_name in feature_names) {
    letter_data[[feature_name]] <- as.numeric(letter_data[[feature_name]])
  }

  letter_data
}

extract_best_cv_accuracy <- function(model) {
  best_index <- which.max(model$results$Accuracy)
  model$results$Accuracy[best_index]
}

format_best_tune <- function(model) {
  best_tune <- model$bestTune
  paste(
    sprintf("%s=%s", names(best_tune), as.character(best_tune[1, ])),
    collapse = ", "
  )
}

train_with_timing <- function(
  label,
  formula,
  data,
  method,
  metric,
  tr_control,
  pre_process = NULL,
  tune_grid = NULL,
  ...
) {
  warning_messages <- character()
  start_time <- proc.time()

  fitted_model <- withCallingHandlers(
    train(
      formula,
      data = data,
      method = method,
      metric = metric,
      trControl = tr_control,
      preProcess = pre_process,
      tuneGrid = tune_grid,
      ...
    ),
    warning = function(warning) {
      warning_messages <<- c(warning_messages, conditionMessage(warning))
      invokeRestart("muffleWarning")
    }
  )

  elapsed_seconds <- unname((proc.time() - start_time)[["elapsed"]])
  message(sprintf("%s training time: %.2f seconds", label, elapsed_seconds))

  list(
    model = fitted_model,
    elapsed_seconds = elapsed_seconds,
    warning_messages = warning_messages
  )
}

write_warning_summary <- function(training_runs, output_path) {
  lines <- c(
    "Training Warning Summary",
    "========================",
    ""
  )

  for (run_name in names(training_runs)) {
    run <- training_runs[[run_name]]
    warning_count <- length(run$warning_messages)

    lines <- c(lines, sprintf("%s: %d warning(s)", run_name, warning_count))

    if (warning_count > 0L) {
      warning_table <- sort(table(run$warning_messages), decreasing = TRUE)

      for (warning_name in names(warning_table)) {
        lines <- c(
          lines,
          sprintf("- %s (x%d)", warning_name, unname(warning_table[[warning_name]]))
        )
      }
    }

    lines <- c(lines, "")
  }

  writeLines(lines, con = output_path)
}

evaluate_model <- function(
  model_slug,
  display_name,
  model_object,
  training_seconds,
  training_warning_count,
  test_data,
  target_name,
  notes
) {
  predictions <- predict(model_object, newdata = test_data)
  confusion <- confusionMatrix(predictions, test_data[[target_name]])

  confusion_matrix <- as.data.frame.matrix(confusion$table)
  write.csv(
    confusion_matrix,
    file = file.path(confusion_dir, paste0(model_slug, "_confusion_matrix.csv")),
    row.names = TRUE
  )

  list(
    model_name = display_name,
    notes = notes,
    cv_accuracy = extract_best_cv_accuracy(model_object),
    test_accuracy = unname(confusion$overall["Accuracy"]),
    training_seconds = training_seconds,
    training_warning_count = training_warning_count,
    best_tune = format_best_tune(model_object),
    confusion = confusion
  )
}

build_summary_text <- function(results_table, split_counts, best_model_name) {
  total_training_seconds <- sum(results_table$training_seconds)
  lines <- c(
    "Comparative Letter Recognition Workflow Summary",
    "================================================",
    "",
    sprintf("Random seed: %d", project_seed),
    sprintf(
      "Train/test split: %d training rows (%.0f%%), %d test rows (%.0f%%)",
      split_counts$train,
      train_fraction * 100,
      split_counts$test,
      (1 - train_fraction) * 100
    ),
    sprintf("Cross-validation: %d-fold CV on the training set", cv_folds),
    sprintf("Total model-training time: %.2f seconds", total_training_seconds),
    "",
    "Preprocessing",
    "-------------",
    "- k-NN, SVM, and ANN: centered and scaled numeric predictors",
    "- Naive Bayes and Decision Tree: no feature scaling applied",
    "",
    "Model comparison",
    "----------------"
  )

  for (row_index in seq_len(nrow(results_table))) {
    row <- results_table[row_index, ]
    lines <- c(
      lines,
      sprintf(
        "- %s | Train Time: %.2fs | CV Accuracy: %.4f | Test Accuracy: %.4f | Tuning: %s",
        row$model,
        row$training_seconds,
        row$cv_accuracy,
        row$test_accuracy,
        row$best_tune
      ),
      sprintf(
        "  Notes: %s Warning count during training: %d.",
        row$notes,
        row$training_warning_count
      )
    )
  }

  lines <- c(
    lines,
    "",
    sprintf("Best-performing model on the test set: %s", best_model_name),
    "",
    "Interpretive comparison",
    "-----------------------",
    "- k-NN is simple and sensitive to the neighborhood size and scaling.",
    "- Naive Bayes is fast, but its conditional independence assumption can limit performance.",
    "- Decision Trees are interpretable, though they can overfit without appropriate pruning.",
    "- SVM emphasizes margin-based separation and can improve with the right kernel choice.",
    "- ANN can model nonlinear structure, but it requires scaling and modest tuning to stabilize training."
  )

  paste(lines, collapse = "\n")
}

ensure_directories()
download_dataset_if_needed(data_url, raw_data_path)

letter_data <- load_letter_data(raw_data_path)
set.seed(project_seed)

train_index <- createDataPartition(letter_data$letter, p = train_fraction, list = FALSE)
train_data <- letter_data[train_index, , drop = FALSE]
test_data <- letter_data[-train_index, , drop = FALSE]

split_counts <- list(train = nrow(train_data), test = nrow(test_data))

cv_control <- trainControl(
  method = "cv",
  number = cv_folds,
  allowParallel = TRUE
)

knn_grid <- expand.grid(k = seq(3, 21, by = 2))
nb_grid <- expand.grid(
  fL = c(0, 1),
  usekernel = c(FALSE, TRUE),
  adjust = c(1, 1.5)
)
tree_grid <- expand.grid(cp = seq(0.0005, 0.02, length.out = 10))
svm_linear_grid <- expand.grid(C = c(0.25, 0.5, 1, 2, 4))
svm_radial_grid <- expand.grid(
  sigma = c(0.005, 0.01, 0.03),
  C = c(0.5, 1, 2, 4)
)
ann_grid <- expand.grid(
  size = c(3, 5, 7),
  decay = c(0, 0.001, 0.01)
)

message("Training k-NN...")
set.seed(project_seed)
knn_run <- train_with_timing(
  label = "k-NN",
  formula = letter ~ .,
  data = train_data,
  method = "knn",
  metric = "Accuracy",
  tr_control = cv_control,
  pre_process = c("center", "scale"),
  tune_grid = knn_grid
)

message("Training Naive Bayes...")
set.seed(project_seed)
nb_run <- train_with_timing(
  label = "Naive Bayes",
  formula = letter ~ .,
  data = train_data,
  method = "nb",
  metric = "Accuracy",
  tr_control = cv_control,
  tune_grid = nb_grid
)

message("Training Decision Tree...")
set.seed(project_seed)
tree_run <- train_with_timing(
  label = "Decision Tree",
  formula = letter ~ .,
  data = train_data,
  method = "rpart",
  metric = "Accuracy",
  tr_control = cv_control,
  tune_grid = tree_grid
)

message("Training SVM (linear)...")
set.seed(project_seed)
svm_linear_run <- train_with_timing(
  label = "SVM (linear)",
  formula = letter ~ .,
  data = train_data,
  method = "svmLinear",
  metric = "Accuracy",
  tr_control = cv_control,
  pre_process = c("center", "scale"),
  tune_grid = svm_linear_grid
)

message("Training SVM (radial)...")
set.seed(project_seed)
svm_radial_run <- train_with_timing(
  label = "SVM (radial)",
  formula = letter ~ .,
  data = train_data,
  method = "svmRadial",
  metric = "Accuracy",
  tr_control = cv_control,
  pre_process = c("center", "scale"),
  tune_grid = svm_radial_grid
)

svm_candidates <- list(
  linear = svm_linear_run$model,
  radial = svm_radial_run$model
)
svm_candidate_scores <- vapply(svm_candidates, extract_best_cv_accuracy, numeric(1))
best_svm_kernel <- names(which.max(svm_candidate_scores))
best_svm_model <- svm_candidates[[best_svm_kernel]]
best_svm_run <- if (best_svm_kernel == "linear") svm_linear_run else svm_radial_run

message("Training ANN...")
set.seed(project_seed)
ann_run <- train_with_timing(
  label = "ANN",
  formula = letter ~ .,
  data = train_data,
  method = "nnet",
  metric = "Accuracy",
  tr_control = cv_control,
  pre_process = c("center", "scale"),
  tune_grid = ann_grid,
  trace = FALSE,
  maxit = 200
)

training_runs <- list(
  "k-NN" = knn_run,
  "Naive Bayes" = nb_run,
  "Decision Tree" = tree_run,
  "SVM (linear)" = svm_linear_run,
  "SVM (radial)" = svm_radial_run,
  "ANN" = ann_run
)

write_warning_summary(
  training_runs = training_runs,
  output_path = file.path(results_dir, "training_warnings.txt")
)

evaluation_results <- list(
  evaluate_model(
    model_slug = "knn",
    display_name = "k-NN",
    model_object = knn_run$model,
    training_seconds = knn_run$elapsed_seconds,
    training_warning_count = length(knn_run$warning_messages),
    test_data = test_data,
    target_name = "letter",
    notes = "Scaled predictors; tuned odd k values from 3 to 21."
  ),
  evaluate_model(
    model_slug = "naive_bayes",
    display_name = "Naive Bayes",
    model_object = nb_run$model,
    training_seconds = nb_run$elapsed_seconds,
    training_warning_count = length(nb_run$warning_messages),
    test_data = test_data,
    target_name = "letter",
    notes = paste(
      "No scaling;",
      "tuned Laplace smoothing and optional kernel density estimation.",
      "Repeated zero-probability warnings are common for Naive Bayes on continuous features and were captured separately."
    )
  ),
  evaluate_model(
    model_slug = "decision_tree",
    display_name = "Decision Tree",
    model_object = tree_run$model,
    training_seconds = tree_run$elapsed_seconds,
    training_warning_count = length(tree_run$warning_messages),
    test_data = test_data,
    target_name = "letter",
    notes = "No scaling; tuned cost-complexity pruning parameter cp."
  ),
  evaluate_model(
    model_slug = "svm",
    display_name = sprintf("SVM (%s kernel)", best_svm_kernel),
    model_object = best_svm_model,
    training_seconds = best_svm_run$elapsed_seconds,
    training_warning_count = length(best_svm_run$warning_messages),
    test_data = test_data,
    target_name = "letter",
    notes = paste(
      "Scaled predictors;",
      sprintf("selected the %s kernel by cross-validated accuracy.", best_svm_kernel)
    )
  ),
  evaluate_model(
    model_slug = "ann",
    display_name = "ANN",
    model_object = ann_run$model,
    training_seconds = ann_run$elapsed_seconds,
    training_warning_count = length(ann_run$warning_messages),
    test_data = test_data,
    target_name = "letter",
    notes = "Scaled predictors; tuned hidden-layer size and weight decay for a single hidden layer network."
  )
)

results_table <- do.call(
  rbind,
  lapply(evaluation_results, function(result) {
    data.frame(
      model = result$model_name,
      notes = result$notes,
      training_seconds = result$training_seconds,
      training_warning_count = result$training_warning_count,
      cv_accuracy = result$cv_accuracy,
      test_accuracy = result$test_accuracy,
      best_tune = result$best_tune,
      stringsAsFactors = FALSE
    )
  })
)

results_table <- results_table[order(results_table$test_accuracy, decreasing = TRUE), ]
write.csv(results_table, file = file.path(results_dir, "model_comparison.csv"), row.names = FALSE)

best_model_name <- results_table$model[1]
summary_text <- build_summary_text(results_table, split_counts, best_model_name)
writeLines(summary_text, con = file.path(results_dir, "project_summary.txt"))

message("")
message("Analysis complete.")
message("Best test-set model: ", best_model_name)
message("Comparison table written to: ", file.path(results_dir, "model_comparison.csv"))
message("Summary written to: ", file.path(results_dir, "project_summary.txt"))
message("Warning summary written to: ", file.path(results_dir, "training_warnings.txt"))
