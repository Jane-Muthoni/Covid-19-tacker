import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set(style="whitegrid")

dates = pd.date_range(start='2021-01-01', periods=100)

data = {
    'date': list(dates) * 3,
    'location': ['CountryA']*100 + ['CountryB']*100 + ['CountryC']*100,
    'total_cases': np.concatenate([
        np.cumsum(np.random.poisson(50, 100)),   
        np.cumsum(np.random.poisson(30, 100))   
    ]),
    'new_cases': np.concatenate([
        np.random.poisson(50, 100),
        np.random.poisson(70, 100),
        np.random.poisson(30, 100)
    ]),
    'total_deaths': np.concatenate([
        np.cumsum(np.random.poisson(5, 100)),
        np.cumsum(np.random.poisson(7, 100)),
        np.cumsum(np.random.poisson(3, 100))
    ]),
    'new_deaths': np.concatenate([
        np.random.poisson(5, 100),
        np.random.poisson(7, 100),
        np.random.poisson(3, 100)
    ]),
    'total_vaccinations': np.concatenate([
        np.cumsum(np.random.poisson(80, 100)),
        np.cumsum(np.random.poisson(100, 100)),
        np.cumsum(np.random.poisson(50, 100))
    ])
}

df = pd.DataFrame(data)

for col in ['total_cases', 'new_cases', 'total_deaths', 'new_deaths', 'total_vaccinations']:
    df[col] = df[col].clip(lower=0)

df['death_rate'] = df.apply(lambda r: r['total_deaths'] / r['total_cases'] if r['total_cases'] > 0 else 0, axis=1)

print("Sample data:")
print(df.head())

print("\nDescriptive statistics:")
print(df.groupby('location')[['total_cases', 'total_deaths', 'total_vaccinations']].max())

plt.figure(figsize=(14, 10))

plt.subplot(3,1,1)
for country in df['location'].unique():
    subset = df[df['location'] == country]
    plt.plot(subset['date'], subset['total_cases'], label=country)
plt.title('Total COVID-19 Cases Over Time')
plt.xlabel('Date')
plt.ylabel('Total Cases')
plt.legend()

plt.subplot(3,1,2)
for country in df['location'].unique():
    subset = df[df['location'] == country]
    plt.plot(subset['date'], subset['total_deaths'], label=country)
plt.title('Total COVID-19 Deaths Over Time')
plt.xlabel('Date')
plt.ylabel('Total Deaths')
plt.legend()

plt.subplot(3,1,3)
for country in df['location'].unique():
    subset = df[df['location'] == country]
    plt.plot(subset['date'], subset['total_vaccinations'], label=country)
plt.title('Total COVID-19 Vaccinations Over Time')
plt.xlabel('Date')
plt.ylabel('Total Vaccinations')
plt.legend()

plt.tight_layout()
plt.show()

latest = df.groupby('location').last().reset_index()

print("\n--- Latest summary by country ---")
for _, row in latest.iterrows():
    print(f"{row['location']}:")
    print(f"  Total Cases: {row['total_cases']}")
    print(f"  Total Deaths: {row['total_deaths']}")
    print(f"  Death Rate: {row['death_rate']:.2%}")
    print(f"  Total Vaccinations: {row['total_vaccinations']}\n")
