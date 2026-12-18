# Dataset attribution

The two included CSV files are aggregates derived by Salma Mohamed and Lojain Ali from **Microsoft Azure Functions Trace 2019**, a sample of Azure Functions workload from July 2019. We filtered the original invocation trace to HTTP-triggered functions, summed invocations per minute and aggregated five-minute intervals across the 14 days. This dataset is not production AWS traffic.

Source: https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md

License: Creative Commons Attribution (CC BY), as stated in the source documentation; full license: https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE. Our included CSV files contain derived aggregate counts, not the original per-function anonymized records. The original archive is not redistributed here.

Required citation: M. Shahrad et al., “Serverless in the Wild: Characterizing and Optimizing the Serverless Workload at a Large Cloud Provider,” USENIX ATC 2020. https://www.usenix.org/conference/atc20/presentation/shahrad

`five_minute_workload.csv`: 4,032 rows plus header; SHA-256 `112403f856579237d56a0f094449af7aae1f70fef47ae69ea35fb9d72e68d72d` (matched original EC2 experiment).
