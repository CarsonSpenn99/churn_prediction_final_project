import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def plot_eda(df: pd.DataFrame)->None:
    """Creates exploratory plots for churn data."""
    churn_countplot=sns.countplot(data=df, x="Churn",stat="proportion")
    churn_countplot.set_title("Churn Frequency Plot")
    plt.show()

    corr=df.corr()
    correlation_matrix =sns.heatmap(corr, annot=True)
    correlation_matrix.set_title("Correlation Matrix")
    plt.show()

    total_v_tenure=sns.scatterplot(data=df,x="Total Spend",y="Tenure",alpha=.25,hue="Churn")
    total_v_tenure.set_title("Total Spend v Tenure")
    plt.show()

    calls_v_age=sns.scatterplot(data=df,x="Support Calls",y="Tenure",hue="Churn",alpha=.25)
    calls_v_age.set_title("Support Calls v Tenure")
    plt.show()

    usage_v_age=sns.scatterplot(data=df, x="Age",y="Usage Frequency",hue="Churn",alpha=.25)
    usage_v_age.set_title("Usage v Age")
    plt.show()

    payment_vs_due=sns.scatterplot(data=df,x="Last Due Date",y="Last Payment Date",hue="Churn",alpha=.25)
    payment_vs_due.set_title("Last Payment Date vs Last Due Date")
    plt.show()

    tenure_vs_lastinteraction=sns.scatterplot(data=df,x="Last Interaction",y="Tenure",alpha=.25,hue="Churn")
    tenure_vs_lastinteraction.set_title("Tenure vs Last Interaction")
    plt.show()

    tenure_vs_usagefreq=sns.scatterplot(data=df,x="Usage Frequency",y="Tenure",alpha=.25,hue="Churn")
    tenure_vs_usagefreq.set_title("Tenure vs Usage Frequency")
    plt.show()

    tenure_vs_paymentdelay=sns.scatterplot(data=df,x="Payment Delay",y="Tenure",alpha=.25,hue="Churn")
    tenure_vs_paymentdelay.set_title("Tenure vs Payment Delay")
    plt.show()

    p_contract=df.pivot_table(values="Age",index="Contract Length",columns="Churn",aggfunc="count")
    p_contract=p_contract/p_contract.sum().sum()
    print(p_contract,"\n")

    p_sub=df.pivot_table(values="Age",index="Subscription Type",columns="Churn",aggfunc="count")
    p_sub=p_sub/p_sub.sum().sum()
    print(p_sub,"\n")

    p_status=df.pivot_table(values="Age",index="Customer Status",columns="Churn",aggfunc="count")
    p_status=p_status/p_status.sum().sum()
    print(p_status,"\n")

    p_gender=df.pivot_table(values="Age",index="Gender",columns="Churn",aggfunc="count")
    p_gender=p_gender/p_gender.sum().sum()
    print(p_gender,"\n")


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.clean_data import clean_data
    df=load_dataset("data/train.csv")
    clean_data(df)
    plot_eda(df)