The Telco Customer Churn dataset is a standard benchmark dataset widely used in data mining and machine learning to demonstrate end-to-end classification pipelines, data cleaning, and business analytics.

It contains raw account records customer accounts from a fictitious telecommunications company, tracking demographics, subscribed services, account details, and retention outcomes.

#### **Customer Identifiers & Demographics**
顾客基本信息，ID 性别 年龄判断 配偶判断 依赖判断
* **customerID**: Unique account ID.
* **gender**: Biological sex (`'Male'`, `'Female'`).
* **SeniorCitizen**: Binary indicator for whether the customer is 65 or older (`1`, `0`).
* **Partner**: Whether the customer lives with a spouse or partner (`'Yes'`, `'No'`).
* **Dependents**: Whether the customer lives with dependents (`'Yes'`, `'No'`).

#### **Account & Contract Details**
账户判断，入网时长 订阅 无纸化支付 支付方式 月/总订阅账单 
* **tenure**: Number of full months the customer has been with the provider.
* **Contract**: Current contract terms (`'Month-to-month'`, `'One year'`, `'Two year'`).
* **PaperlessBilling**: Whether the customer opted for paperless online billing (`'Yes'`, `'No'`).
* **PaymentMethod**: Primary payment method (`'Electronic check'`, `'Mailed check'`, `'Bank transfer (automatic)'`, `'Credit card (automatic)'`).
* **MonthlyCharges**: Current monthly subscription amount in USD.
* **TotalCharges**: Cumulative total amount billed over the customer's entire tenure.

#### **Telecommunication Services**
联系
* **PhoneService**: Whether the customer has home phone service (`'Yes'`, `'No'`).
* **MultipleLines**: Whether the customer has multiple phone lines (`'Yes'`, `'No'`, `'No phone service'`).
* **InternetService**: Type of internet connection (`'DSL'`, `'Fiber optic'`, `'No'`).

#### **Add-On Digital Services**
其他数字设备
* **OnlineSecurity**: Network security and firewall defense (`'Yes'`, `'No'`, `'No internet service'`).
* **OnlineBackup**: Cloud data backup storage (`'Yes'`, `'No'`, `'No internet service'`).
* **DeviceProtection**: Hardware insurance/protection plan (`'Yes'`, `'No'`, `'No internet service'`).
* **TechSupport**: Priority technical support service (`'Yes'`, `'No'`, `'No internet service'`).
* **StreamingTV**: Streaming TV service over broadband (`'Yes'`, `'No'`, `'No internet service'`).
* **StreamingMovies**: Streaming movie catalog service (`'Yes'`, `'No'`, `'No internet service'`).

#### **Target Label**
目标：流失
* **Churn**: **Primary Predictive Target- `y`**. Indicates whether the customer left the company within the last month (`'Yes'`, `'No'`).
