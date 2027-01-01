# RetailPulse

![RetailPulse Power BI report, page 1](assets/page-1.png)

RetailPulse is a retail sales and customer analytics project built with Python and Power BI. It takes customer, product, and sales source data through a small data pipeline and into an interactive report for exploring business performance.

## Project Overview

The pipeline has three stages: source ingestion to bronze, cleaning and standardization to silver, then dimensional modeling and validation to gold. The gold outputs provide the fact and dimensions used by the Power BI report. The transformations include data-quality checks, customer and product dimensions, and Sri Lankan geography fields.

The Power BI report presents sales performance, customer and product analysis, geography, and order operations. It is delivered in both Power BI Desktop and source-controlled project formats:

- [Power BI report](Report.pbix)
- [Power BI Project](PBIP/Report.pbip)

## Technology and Skills

Python, Pandas, exploratory data analysis, data cleaning, ETL pipeline design, dimensional modeling, SCD Type 2, data validation, Power BI data modeling, DAX, and interactive data visualization.

## Pipeline Note

Pandas functions are used to run and organize the pipeline stages instead of Apache Airflow. This keeps the portfolio implementation simple and lightweight while still demonstrating a staged, repeatable data workflow.
