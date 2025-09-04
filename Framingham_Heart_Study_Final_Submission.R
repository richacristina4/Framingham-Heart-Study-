# 1. Load Libraries
library(dplyr)
library(ggplot2)
library(caret)
library(GGally)
library(car)
library(lmtest)
library(MASS)
library(randomForest)

# 2. Load Dataset
data <- read.csv("/Users/apple/Downloads/framingham.csv")  
data <- na.omit(data)

# 3. Initial Data Check
str(data)
head(data)
dim(data)
colSums(is.na(data))

# 4. EDA Charts (matching PPT colors)
# CHD Outcome
ggplot(data, aes(x=factor(TenYearCHD))) +
  geom_bar(fill="#1f78b4") +
  labs(title="CHD Outcome Distribution", x="Ten Year CHD (0=No, 1=Yes)", y="Count") +
  theme_minimal()

# Age vs Cholesterol (color by CHD)
ggplot(data, aes(x=age, y=totChol, color=factor(TenYearCHD))) +
  geom_point(alpha=0.6) +
  scale_color_manual(values=c("#33a02c", "#e31a1c")) +
  labs(title="Age vs Cholesterol by CHD", x="Age", y="Total Cholesterol", color="CHD Status") +
  theme_minimal()

# BMI by CHD
ggplot(data, aes(x=factor(TenYearCHD), y=BMI)) +
  geom_boxplot(fill="#b2df8a") +
  labs(title="BMI by CHD", x="CHD Status (0=No, 1=Yes)", y="BMI") +
  theme_minimal()

# Correlation Matrix
corr_data <- dplyr::select(data, age, BMI, totChol, sysBP, diaBP, glucose, heartRate)
ggcorr(corr_data, label=TRUE, label_round=2)

# 5. Feature Selection
model_data <- dplyr::select(data, age, BMI, totChol, cigsPerDay, glucose, heartRate, male, education, currentSmoker, BPMeds, prevalentHyp, sysBP)

# 6. Train-Test Split
set.seed(123)
trainIndex <- createDataPartition(model_data$sysBP, p=0.8, list=FALSE)
train <- model_data[trainIndex, ]
test <- model_data[-trainIndex, ]

# 7. Predictors vs sysBP 
ggplot(train, aes(x=age, y=sysBP)) +
  geom_point(color="#1f78b4") +
  geom_smooth(method="lm", color="red") +
  labs(title="Age vs Systolic BP", x="Age", y="Systolic BP") +
  theme_minimal()

ggplot(train, aes(x=BMI, y=sysBP)) +
  geom_point(color="#33a02c") +
  geom_smooth(method="lm", color="red") +
  labs(title="BMI vs Systolic BP", x="BMI", y="Systolic BP") +
  theme_minimal()

ggplot(train, aes(x=totChol, y=sysBP)) +
  geom_point(color="#e31a1c") +
  geom_smooth(method="lm", color="red") +
  labs(title="Cholesterol vs Systolic BP", x="Total Cholesterol", y="Systolic BP") +
  theme_minimal()

# 8. Model Building
simple_model <- lm(sysBP ~ ., data=train)
simple_pred <- predict(simple_model, newdata=test)
Simple_R2 <- cor(test$sysBP, simple_pred)^2
Simple_R2_percent <- round(Simple_R2*100,2)

loglin_model <- lm(log(sysBP) ~ age + BMI + totChol + cigsPerDay + glucose + heartRate + male + education + currentSmoker + BPMeds + prevalentHyp, data=train)
loglin_pred <- predict(loglin_model, newdata=test)
loglin_pred_rev <- exp(loglin_pred)
LogLin_R2 <- cor(test$sysBP, loglin_pred_rev)^2
LogLin_R2_percent <- round(LogLin_R2*100,2)

loglog_model <- lm(log(sysBP) ~ log(age) + log(BMI) + log(totChol) + log(cigsPerDay+1) + log(glucose) + log(heartRate) + log(male+1) + log(education+1) + log(currentSmoker+1) + log(BPMeds+1) + log(prevalentHyp+1), data=train)
loglog_pred <- predict(loglog_model, newdata=test)
loglog_pred_rev <- exp(loglog_pred)
LogLog_R2 <- cor(test$sysBP, loglog_pred_rev)^2
LogLog_R2_percent <- round(LogLog_R2*100,2)

set.seed(123)
rf_model <- randomForest(sysBP ~ ., data=train, ntree=1000, importance=TRUE)
rf_pred <- predict(rf_model, newdata=test)
RF_R2 <- cor(rf_pred, test$sysBP)^2
RF_R2_percent <- round(RF_R2*100,2)

# 9. R² Comparison Table
model_r2_summary <- data.frame(
  Model = c("Simple Linear Regression", "Log-Linear Regression", "Log-Log Linear Regression", "Random Forest (1000 trees)"),
  R2_Score = round(c(Simple_R2, LogLin_R2, LogLog_R2, RF_R2), 3),
  R2_Percentage = c(Simple_R2_percent, LogLin_R2_percent, LogLog_R2_percent, RF_R2_percent)
)
print(model_r2_summary)

# 10. Feature Importance Plot
importance_df <- data.frame(Feature=rownames(importance(rf_model)), Importance=importance(rf_model)[,1])
importance_df <- importance_df %>% arrange(desc(Importance))
ggplot(importance_df, aes(x=reorder(Feature, Importance), y=Importance)) +
  geom_bar(stat="identity", fill="#1f78b4") +
  coord_flip() +
  labs(title="Random Forest - Feature Importance", x="Feature", y="Importance")

# 11. Diagnostics
# Residual plots
par(mfrow=c(2,2))
plot(simple_model)
par(mfrow=c(1,1))

# Multicollinearity
vif(simple_model)

# Durbin-Watson
dwtest(simple_model)

# Breusch-Pagan Test
bptest(simple_model)

# Box-Cox (Optional)
boxcox(simple_model)

