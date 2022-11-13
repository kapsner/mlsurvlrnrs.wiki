-   <a href="#preprocessing" id="toc-preprocessing">Preprocessing</a>
    -   <a href="#import-and-prepare-data"
        id="toc-import-and-prepare-data">Import and Prepare Data</a>
    -   <a href="#general-configurarions"
        id="toc-general-configurarions">General Configurarions</a>
    -   <a href="#generate-training--and-test-data"
        id="toc-generate-training--and-test-data">Generate Training- and Test
        Data</a>
    -   <a href="#generate-training-data-folds"
        id="toc-generate-training-data-folds">Generate Training Data Folds</a>
-   <a href="#experiments" id="toc-experiments">Experiments</a>
    -   <a href="#prepare-experiments" id="toc-prepare-experiments">Prepare
        Experiments</a>
    -   <a href="#hyperparameter-tuning"
        id="toc-hyperparameter-tuning">Hyperparameter Tuning</a>
        -   <a href="#grid-search" id="toc-grid-search">Grid Search</a>
        -   <a href="#bayesian-optimization" id="toc-bayesian-optimization">Bayesian
            Optimization</a>
    -   <a href="#k-fold-cross-validation"
        id="toc-k-fold-cross-validation">k-Fold Cross Validation</a>
    -   <a href="#nested-cross-validation"
        id="toc-nested-cross-validation">Nested Cross Validation</a>
        -   <a href="#inner-grid-search" id="toc-inner-grid-search">Inner Grid
            Search</a>
        -   <a href="#inner-bayesian-optimization"
            id="toc-inner-bayesian-optimization">Inner Bayesian Optimization</a>
    -   <a href="#holdout-test-dataset-performance"
        id="toc-holdout-test-dataset-performance">Holdout Test Dataset
        Performance</a>
        -   <a href="#predict-outcome-in-holdout-test-dataset"
            id="toc-predict-outcome-in-holdout-test-dataset">Predict Outcome in
            Holdout Test Dataset</a>
        -   <a href="#evaluate-performance-on-holdout-test-dataset"
            id="toc-evaluate-performance-on-holdout-test-dataset">Evaluate
            Performance on Holdout Test Dataset</a>

``` r
library(mlexperiments)
library(mlsurvlrnrs)
```

See
<https://github.com/kapsner/mlsurvlrnrs/blob/main/R/learner_surv_glmnet_cox.R>
for implementation details.

# Preprocessing

## Import and Prepare Data

``` r
dataset <- survival::colon |>
  data.table::as.data.table() |>
  na.omit()
dataset <- dataset[get("etype") == 2, ]

surv_cols <- c("status", "time", "rx")
feature_cols <- colnames(dataset)[3:(ncol(dataset) - 1)]
```

## General Configurarions

``` r
seed <- 123
if (isTRUE(as.logical(Sys.getenv("_R_CHECK_LIMIT_CORES_")))) {
  # on cran
  ncores <- 2L
} else {
  ncores <- ifelse(
    test = parallel::detectCores() > 4,
    yes = 4L,
    no = ifelse(
      test = parallel::detectCores() < 2L,
      yes = 1L,
      no = parallel::detectCores()
    )
  )
}
options("mlexperiments.bayesian.max_init" = 10L)
```

## Generate Training- and Test Data

``` r
split_vector <- splitTools::multi_strata(
  df = dataset[, .SD, .SDcols = surv_cols],
  strategy = "kmeans",
  k = 4
)

data_split <- splitTools::partition(
  y = split_vector,
  p = c(train = 0.7, test = 0.3),
  type = "stratified",
  seed = seed
)

train_x <- model.matrix(
  ~ -1 + .,
  dataset[
    data_split$train, .SD, .SDcols = setdiff(feature_cols, surv_cols[1:2])
  ]
)
train_y <- survival::Surv(
  event = (dataset[data_split$train, get("status")] |>
             as.character() |>
             as.integer()),
  time = dataset[data_split$train, get("time")],
  type = "right"
)
split_vector_train <- splitTools::multi_strata(
  df = dataset[data_split$train, .SD, .SDcols = surv_cols],
  strategy = "kmeans",
  k = 4
)


test_x <- model.matrix(
  ~ -1 + .,
  dataset[data_split$test, .SD, .SDcols = setdiff(feature_cols, surv_cols[1:2])]
)
test_y <- survival::Surv(
  event = (dataset[data_split$test, get("status")] |>
             as.character() |>
             as.integer()),
  time = dataset[data_split$test, get("time")],
  type = "right"
)
```

## Generate Training Data Folds

``` r
fold_list <- splitTools::create_folds(
  y = split_vector_train,
  k = 3,
  type = "stratified",
  seed = seed
)
```

# Experiments

## Prepare Experiments

``` r
# required learner arguments, not optimized
learner_args <- NULL

# set arguments for predict function and performance metric,
# required for mlexperiments::MLCrossValidation and
# mlexperiments::MLNestedCV
predict_args <- NULL
performance_metric <- c_index
performance_metric_args <- NULL
return_models <- FALSE

# required for grid search and initialization of bayesian optimization
parameter_grid <- expand.grid(
  alpha = seq(0, 1, 0.05)
)
# reduce to a maximum of 10 rows
if (nrow(parameter_grid) > 10) {
  set.seed(123)
  sample_rows <- sample(seq_len(nrow(parameter_grid)), 10, FALSE)
  parameter_grid <- kdry::mlh_subset(parameter_grid, sample_rows)
}

# required for bayesian optimization
parameter_bounds <- list(
  alpha = c(0., 1.)
)
optim_args <- list(
  iters.n = ncores,
  kappa = 3.5,
  acq = "ucb"
)
```

## Hyperparameter Tuning

### Grid Search

``` r
tuner <- mlexperiments::MLTuneParameters$new(
  learner = LearnerSurvGlmnetCox$new(),
  strategy = "grid",
  ncores = ncores,
  seed = seed
)

tuner$parameter_grid <- parameter_grid
tuner$learner_args <- learner_args
tuner$split_type <- "stratified"
tuner$split_vector <- split_vector_train

tuner$set_data(
  x = train_x,
  y = train_y
)

tuner_results_grid <- tuner$execute(k = 3)
#> 
#> Parameter settings [=================>------------------------------------------------------------------------] 2/10 ( 20%)
#> Parameter settings [==========================>---------------------------------------------------------------] 3/10 ( 30%)
#> Parameter settings [===================================>------------------------------------------------------] 4/10 ( 40%)
#> Parameter settings [============================================>---------------------------------------------] 5/10 ( 50%)
#> Parameter settings [=====================================================>------------------------------------] 6/10 ( 60%)
#> Parameter settings [==============================================================>---------------------------] 7/10 ( 70%)
#> Parameter settings [=======================================================================>------------------] 8/10 ( 80%)
#> Parameter settings [================================================================================>---------] 9/10 ( 90%)
#> Parameter settings [=========================================================================================] 10/10 (100%)                                                                                                                            
head(tuner_results_grid)
#>    setting_id metric_optim_mean     lambda alpha
#> 1:          1         0.6640539 0.03061261  0.70
#> 2:          2         0.6641914 0.02867899  0.90
#> 3:          3         0.6641417 0.03296742  0.65
#> 4:          4         0.6650692 0.21428824  0.10
#> 5:          5         0.6645893 0.06295032  0.45
#> 6:          6         0.6655937 0.39050292  0.05
```

### Bayesian Optimization

``` r
tuner <- mlexperiments::MLTuneParameters$new(
  learner = LearnerSurvGlmnetCox$new(),
  strategy = "bayesian",
  ncores = ncores,
  seed = seed
)

tuner$parameter_grid <- parameter_grid
tuner$parameter_bounds <- parameter_bounds

tuner$learner_args <- learner_args
tuner$optim_args <- optim_args

tuner$split_type <- "stratified"
tuner$split_vector <- split_vector_train

tuner$set_data(
  x = train_x,
  y = train_y
)

tuner_results_bayesian <- tuner$execute(k = 3)
#> 
#> Registering parallel backend using 4 cores.
head(tuner_results_bayesian)
#>    Epoch setting_id alpha gpUtility acqOptimum inBounds Elapsed     Score metric_optim_mean     lambda errorMessage
#> 1:     0          1  0.70        NA      FALSE     TRUE   1.242 0.6640539         0.6640539 0.03061261           NA
#> 2:     0          2  0.90        NA      FALSE     TRUE   1.254 0.6641914         0.6641914 0.02867899           NA
#> 3:     0          3  0.65        NA      FALSE     TRUE   1.236 0.6641417         0.6641417 0.03296742           NA
#> 4:     0          4  0.10        NA      FALSE     TRUE   1.316 0.6650692         0.6650692 0.21428824           NA
#> 5:     0          5  0.45        NA      FALSE     TRUE   0.348 0.6645893         0.6645893 0.06295032           NA
#> 6:     0          6  0.05        NA      FALSE     TRUE   0.424 0.6655937         0.6655937 0.39050292           NA
```

## k-Fold Cross Validation

``` r
validator <- mlexperiments::MLCrossValidation$new(
  learner = LearnerSurvGlmnetCox$new(),
  fold_list = fold_list,
  ncores = ncores,
  seed = seed
)

validator$learner_args <- tuner$results$best.setting[-1]

validator$predict_args <- predict_args
validator$performance_metric <- performance_metric
validator$performance_metric_args <- performance_metric_args
validator$return_models <- return_models

validator$set_data(
  x = train_x,
  y = train_y
)

validator_results <- validator$execute()
#> 
#> CV fold: Fold1
#> 
#> CV fold: Fold2
#> 
#> CV fold: Fold3
head(validator_results)
#>     fold performance        alpha    lambda
#> 1: Fold1   0.6473122 0.0009792652 0.3923057
#> 2: Fold2   0.6786452 0.0009792652 0.3923057
#> 3: Fold3   0.6729136 0.0009792652 0.3923057
```

## Nested Cross Validation

### Inner Grid Search

``` r
validator <- mlexperiments::MLNestedCV$new(
  learner = LearnerSurvGlmnetCox$new(),
  strategy = "grid",
  fold_list = fold_list,
  k_tuning = 3L,
  ncores = ncores,
  seed = seed
)

validator$parameter_grid <- parameter_grid
validator$learner_args <- learner_args
validator$split_type <- "stratified"
validator$split_vector <- split_vector_train

validator$predict_args <- predict_args
validator$performance_metric <- performance_metric
validator$performance_metric_args <- performance_metric_args
validator$return_models <- return_models

validator$set_data(
  x = train_x,
  y = train_y
)

validator_results <- validator$execute()
#> 
#> CV fold: Fold1
#> 
#> Parameter settings [=================>------------------------------------------------------------------------] 2/10 ( 20%)
#> Parameter settings [==========================>---------------------------------------------------------------] 3/10 ( 30%)
#> Parameter settings [===================================>------------------------------------------------------] 4/10 ( 40%)
#> Parameter settings [============================================>---------------------------------------------] 5/10 ( 50%)
#> Parameter settings [=====================================================>------------------------------------] 6/10 ( 60%)
#> Parameter settings [==============================================================>---------------------------] 7/10 ( 70%)
#> Parameter settings [=======================================================================>------------------] 8/10 ( 80%)
#> Parameter settings [================================================================================>---------] 9/10 ( 90%)
#> Parameter settings [=========================================================================================] 10/10 (100%)                                                                                                                            
#> CV fold: Fold2
#> CV progress [================================================================>---------------------------------] 2/3 ( 67%)
#> 
#> Parameter settings [=================>------------------------------------------------------------------------] 2/10 ( 20%)
#> Parameter settings [==========================>---------------------------------------------------------------] 3/10 ( 30%)
#> Parameter settings [===================================>------------------------------------------------------] 4/10 ( 40%)
#> Parameter settings [============================================>---------------------------------------------] 5/10 ( 50%)
#> Parameter settings [=====================================================>------------------------------------] 6/10 ( 60%)
#> Parameter settings [==============================================================>---------------------------] 7/10 ( 70%)
#> Parameter settings [=======================================================================>------------------] 8/10 ( 80%)
#> Parameter settings [================================================================================>---------] 9/10 ( 90%)
#> Parameter settings [=========================================================================================] 10/10 (100%)                                                                                                                            
#> CV fold: Fold3
#> CV progress [==================================================================================================] 3/3 (100%)
#>                                                                                                                             
#> Parameter settings [=================>------------------------------------------------------------------------] 2/10 ( 20%)
#> Parameter settings [==========================>---------------------------------------------------------------] 3/10 ( 30%)
#> Parameter settings [===================================>------------------------------------------------------] 4/10 ( 40%)
#> Parameter settings [============================================>---------------------------------------------] 5/10 ( 50%)
#> Parameter settings [=====================================================>------------------------------------] 6/10 ( 60%)
#> Parameter settings [==============================================================>---------------------------] 7/10 ( 70%)
#> Parameter settings [=======================================================================>------------------] 8/10 ( 80%)
#> Parameter settings [================================================================================>---------] 9/10 ( 90%)
#> Parameter settings [=========================================================================================] 10/10 (100%)                                                                                                                            
head(validator_results)
#>     fold performance    lambda alpha
#> 1: Fold1   0.6505175 1.1814283  0.05
#> 2: Fold2   0.6727115 0.3817468  0.05
#> 3: Fold3   0.6702956 1.4872253  0.05
```

### Inner Bayesian Optimization

``` r
validator <- mlexperiments::MLNestedCV$new(
  learner = LearnerSurvGlmnetCox$new(),
  strategy = "bayesian",
  fold_list = fold_list,
  k_tuning = 3L,
  ncores = ncores,
  seed = 312
)

validator$parameter_grid <- parameter_grid
validator$learner_args <- learner_args
validator$split_type <- "stratified"
validator$split_vector <- split_vector_train


validator$parameter_bounds <- parameter_bounds
validator$optim_args <- optim_args

validator$predict_args <- predict_args
validator$performance_metric <- performance_metric
validator$performance_metric_args <- performance_metric_args
validator$return_models <- TRUE

validator$set_data(
  x = train_x,
  y = train_y
)

validator_results <- validator$execute()
#> 
#> CV fold: Fold1
#> 
#> Registering parallel backend using 4 cores.
#> 
#> CV fold: Fold2
#> CV progress [================================================================>---------------------------------] 2/3 ( 67%)
#> 
#> Registering parallel backend using 4 cores.
#> 
#> CV fold: Fold3
#> CV progress [==================================================================================================] 3/3 (100%)
#>                                                                                                                             
#> Registering parallel backend using 4 cores.
head(validator_results)
#>     fold performance alpha    lambda
#> 1: Fold1   0.6479132  0.00 0.5638653
#> 2: Fold2   0.6600107  0.25 0.2558927
#> 3: Fold3   0.6761701  0.10 0.4670104
```

## Holdout Test Dataset Performance

### Predict Outcome in Holdout Test Dataset

``` r
preds_glmnet <- mlexperiments::predictions(
  object = validator,
  newdata = test_x
)
```

### Evaluate Performance on Holdout Test Dataset

``` r
perf_glmnet <- mlexperiments::performance(
  object = validator,
  prediction_results = preds_glmnet,
  y_ground_truth = test_y
)
perf_glmnet
#>    model performance
#> 1: Fold1   0.6433277
#> 2: Fold2   0.6486297
#> 3: Fold3   0.6404429
```
