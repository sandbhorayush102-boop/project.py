import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# making up some data about gaming videos since we need a raw dataset
np.random.seed(42)
data = {
    'video_id': range(1, 101),
    'views': np.random.randint(10000, 500000, 100),
    'likes': np.random.randint(500, 20000, 100),
    'category': np.random.choice(['gta 5', 'minecraft', 'vlog', 'reactions'], 100)
}
df = pd.DataFrame(data)

# messing it up on purpose so we have something to clean
# adding some duplicate rows
df = pd.concat([df, df.iloc[:4]], ignore_index=True)

# adding missing values (nans)
df.loc[12:15, 'likes'] = np.nan
df.loc[45:48, 'views'] = np.nan

# adding crazy outliers (like a video going viral)
df.loc[50, 'views'] = 5000000 
df.loc[51, 'views'] = 8000000

# --- 1. cleaning the data ---

# drop the duplicates
df = df.drop_duplicates()

# fill missing values with median so it doesn't mess up our averages
df['likes'] = df['likes'].fillna(df['likes'].median())
df['views'] = df['views'].fillna(df['views'].median())

# fix the outliers using the iqr method
q1 = df['views'].quantile(0.25)
q3 = df['views'].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

# filter the dataframe to keep only the normal data
clean_df = df[(df['views'] >= lower) & (df['views'] <= upper)]

# --- 2. data visualization (dashboard) ---

# set up a 2x2 grid for the visual report
sns.set_theme(style="darkgrid")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Gaming Channel Data Insights', fontsize=16)

# plot 1: distribution of views
sns.histplot(clean_df['views'], kde=True, ax=axes[0, 0], color='purple')
axes[0, 0].set_title('views distribution')

# plot 2: checking for outliers in likes
sns.boxplot(x=clean_df['likes'], ax=axes[0, 1], color='cyan')
axes[0, 1].set_title('likes spread (no outliers)')

# plot 3: average views per category
avg_views = clean_df.groupby('category')['views'].mean().reset_index()
sns.barplot(x='category', y='views', data=avg_views, ax=axes[1, 0], palette='pastel', hue='category', legend=False)
axes[1, 0].set_title('avg views by category')

# plot 4: views vs likes
sns.scatterplot(x='views', y='likes', hue='category', data=clean_df, ax=axes[1, 1])
axes[1, 1].set_title('views vs likes')

plt.tight_layout()

# save the chart so we can upload it
plt.savefig('dashboard.png')
plt.show()
