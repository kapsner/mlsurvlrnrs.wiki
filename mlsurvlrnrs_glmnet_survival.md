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
    -   <a href="#comparison-with-cox-proportional-hazards-regression"
        id="toc-comparison-with-cox-proportional-hazards-regression">Comparison
        with Cox Proportional Hazards Regression</a>
        -   <a href="#test-fold-equality" id="toc-test-fold-equality">Test Fold
            Equality</a>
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
#> 1:          1         0.6659540 0.04376071  0.70
#> 2:          2         0.6656196 0.03403611  0.90
#> 3:          3         0.6658427 0.04712692  0.65
#> 4:          4         0.6693432 0.27911190  0.10
#> 5:          5         0.6665039 0.06202487  0.45
#> 6:          6         0.6699174 0.46344720  0.05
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
#> 1:     0          1  0.70        NA      FALSE     TRUE   1.402 0.6659540         0.6659540 0.04376071           NA
#> 2:     0          2  0.90        NA      FALSE     TRUE   1.461 0.6656196         0.6656196 0.03403611           NA
#> 3:     0          3  0.65        NA      FALSE     TRUE   1.396 0.6658427         0.6658427 0.04712692           NA
#> 4:     0          4  0.10        NA      FALSE     TRUE   1.500 0.6693432         0.6693432 0.27911190           NA
#> 5:     0          5  0.45        NA      FALSE     TRUE   0.398 0.6665039         0.6665039 0.06202487           NA
#> 6:     0          6  0.05        NA      FALSE     TRUE   0.515 0.6699174         0.6699174 0.46344720           NA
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
#>     fold performance      alpha   lambda
#> 1: Fold1   0.6365530 0.01159355 1.143746
#> 2: Fold2   0.6977909 0.01159355 1.143746
#> 3: Fold3   0.6763600 0.01159355 1.143746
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
#> 1: Fold1   0.6367132 1.4497585  0.05
#> 2: Fold2   0.6980478 0.4100988  0.05
#> 3: Fold3   0.6515782 0.1281283  0.50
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
#>     fold performance     alpha    lambda
#> 1: Fold1   0.6308486 0.0000000 0.7593949
#> 2: Fold2   0.6870986 0.1500000 0.3465833
#> 3: Fold3   0.6738751 0.0368765 0.5688752
```

## Comparison with Cox Proportional Hazards Regression

See
<https://github.com/kapsner/mlsurvlrnrs/blob/main/R/learner_surv_coxph_cox.R>
for implementation details.

``` r
validator_coxph <- mlexperiments::MLCrossValidation$new(
  learner = LearnerSurvCoxPHCox$new(),
  fold_list = fold_list,
  ncores = ncores,
  seed = seed
)
validator_coxph$performance_metric <- performance_metric
validator_coxph$performance_metric_args <- performance_metric_args
validator_coxph$return_models <- TRUE
validator_coxph$set_data(
  x = train_x,
  y = train_y
)
validator_coxph_results <- validator_coxph$execute()
#> 
#> CV fold: Fold1
#> Parameter 'ncores' is ignored for learner 'LearnerSurvCoxPHCox'.
#> 
#> CV fold: Fold2
#> Parameter 'ncores' is ignored for learner 'LearnerSurvCoxPHCox'.
#> 
#> CV fold: Fold3
#> Parameter 'ncores' is ignored for learner 'LearnerSurvCoxPHCox'.
head(validator_coxph_results)
#>     fold performance
#> 1: Fold1   0.6251442
#> 2: Fold2   0.6932314
#> 3: Fold3   0.6611148
```

### Test Fold Equality

``` r
mlexperiments::validate_fold_equality(
  experiments = list(validator, validator_coxph)
)
#> 
#> Testing for identical folds in 1 and 2.
#> 
#> Testing for identical folds in 2 and 1.
```

### Predict Outcome in Holdout Test Dataset

``` r
preds_glmnet <- mlexperiments::predictions(
  object = validator,
  newdata = test_x
)
preds_coxph <- mlexperiments::predictions(
  object = validator_coxph,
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
#> 1: Fold1   0.6385214
#> 2: Fold2   0.6514321
#> 3: Fold3   0.6496842
```

``` r
perf_coxph <- mlexperiments::performance(
  object = validator_coxph,
  prediction_results = preds_coxph,
  y_ground_truth = test_y
)
perf_coxph
#>    model performance
#> 1: Fold1   0.6259286
#> 2: Fold2   0.6413419
#> 3: Fold3   0.6368530
```
