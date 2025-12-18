############################################################
# What's Cooking Kaggle Competition
# Full High-Accuracy TF-IDF + Linear SVM Pipeline (R)
# Uses sparse-safe preprocessing (no large dense matrices)
############################################################

library(tidyverse)
library(jsonlite)
library(textrecipes)
library(tidymodels)
library(LiblineaR)


############################################################
# 1. LOAD JSON DATA (DO NOT UNNEST INGREDIENTS)
############################################################

setwd("C:/Users/HongtingWang/Documents/STAT 348 - Predictive Analytics/KaggleWhatsCooking/data")

trainSet <- read_file("./train.json") %>% fromJSON()
testSet  <- read_file("./test.json") %>% fromJSON()


############################################################
# 2. CONVERT INGREDIENT LIST → SINGLE TEXT STRING PER ROW
############################################################

train_df <- trainSet %>%
  mutate(
    ingredients_text = map_chr(ingredients, ~ paste(.x, collapse = " "))
  ) %>%
  select(id, cuisine, ingredients_text)

test_df <- testSet %>%
  mutate(
    ingredients_text = map_chr(ingredients, ~ paste(.x, collapse = " "))
  ) %>%
  select(id, ingredients_text)


############################################################
# 3. RECIPE: TOKENIZE → FILTER VOCAB → TF-IDF
############################################################

rec <- recipe(cuisine ~ ingredients_text, data = train_df) %>%
  step_tokenize(ingredients_text) %>%
  step_tokenfilter(ingredients_text, max_tokens = 3000) %>%  # safe & fast
  step_tfidf(ingredients_text)


############################################################
# 4. MODEL: LINEAR SVM (LiblineaR) — BEST FOR SPARSE TEXT
############################################################

svm_spec <- svm_linear(
  mode = "classification",
  cost = tune()
) %>%
  set_engine("LiblineaR")


############################################################
# 5. WORKFLOW
############################################################

wf <- workflow() %>%
  add_recipe(rec) %>%
  add_model(svm_spec)


############################################################
# 6. 5-FOLD CROSS-VALIDATION
############################################################

set.seed(123)
folds <- vfold_cv(train_df, v = 5)


############################################################
# 7. TUNE COST PARAMETER
############################################################

grid <- tibble(cost = c(0.001, 0.01, 0.1, 1, 10))

tuned <- tune_grid(
  wf,
  resamples = folds,
  grid = grid,
  metrics = metric_set(accuracy)
)

best_params <- select_best(tuned, metric = "accuracy")
best_params


############################################################
# 8. FINAL MODEL FIT
############################################################

final_wf <- finalize_workflow(wf, best_params)

final_fit <- fit(final_wf, train_df)


############################################################
# 9. PREDICT ON TEST SET
############################################################

test_pred <- predict(final_fit, test_df)

submission <- tibble(
  id = test_df$id,
  cuisine = test_pred$.pred_class
)


############################################################
# 10. WRITE SUBMISSION FILE
############################################################

write_csv(submission, "submission.csv")

cat("Submission file written: submission.csv\n")