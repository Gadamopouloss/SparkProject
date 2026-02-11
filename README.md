# Big Data Processing with Apache Spark and Power BI

## Overview

This project implements a dimensional Data Warehouse for large-scale crime data in Los Angeles (2020–2023) using Apache Spark for distributed ETL and Power BI for analytics.

It supports OLAP-style workloads, allowing multi-dimensional analysis across time, geography, crime types, facilities, weapons, case status, and victim demographics. All analysis runs on the Star Schema warehouse, not directly on the raw CSV dataset.

Dataset size: 246,416 records, 18 fields per record.

---

## Architecture

The pipeline follows a standard analytical flow:

1. Raw CSV
2. Distributed ETL with Spark DataFrame API
3. Dimensional modeling using Star Schema
4. Aggregations and cube operations
5. Visualization in Power BI

The Spark session runs locally using all available CPU cores:

```python
.master("local[*]")
```

The design can scale to cluster deployment without code changes.

---

## Dimensional Modeling

The Star Schema consists of one fact table and several dimensions.

### Fact Table – Fact_Crime

Grain: one row per crime incident (CaseID).
Includes foreign keys to all dimensions and key measures: DateOccured, AreaCode, CrimeCode, PremisCode, WeaponCode, CaseStatusCode, VictimID, VictimAge, Latitude, Longitude.

Caching is used to improve performance for repeated queries.

### Dimensions

* **Dim_Area:** AreaCode, AreaName
* **Dim_Crime:** CrimeCode, CrimeDescription
* **Dim_Premis:** PremisCode, PremisDescription
* **Dim_Weapon:** WeaponCode, Weapon
* **Dim_Status:** CaseStatusCode, CaseStatusDescription
* **Dim_Victim:** VictimID (surrogate), VictimSex, VictimDescentCode, VictimDescent
* **Dim_Date:** DateOccured, Year, Month, Day

VictimID is generated with `monotonically_increasing_id()`, providing a distributed-safe surrogate key.

---

## ETL Pipeline

Implemented in `main.py`:

1. **Data Ingestion:** read CSV (`;` delimiter, header, schema inference)
2. **Type Casting:** ensure DateType, IntegerType, DoubleType for critical fields
3. **Dimension Extraction:** distinct projections to remove duplicates
4. **Surrogate Key Generation:** for victims
5. **Fact Table Construction:** join with dimensions, retain keys and measures, cache for performance

---

## Analytical Workloads

Queries operate exclusively on the Star Schema. Each report is exported as a single CSV.

* **Report 1:** incidents per Area and Premis (sorted by Area asc, Total desc)
* **Report 2:** top 10 Crime types (Total desc)
* **Report 3:** monthly crime trends per Year (chronological)
* **Report 4:** case status per Crime type (alphabetical)
* **Report 5:** victim demographics cube (`cube("VictimDescent", "VictimSex", "VictimAge")`)

---

## Output Structure

Project generates two main folders:

```
.
├── CrimeData.csv
├── main.py
├── SC&PBi.pdf
├── Outputs_Reports/
└── Outputs_StarSchema/
```

**Outputs_Reports/** contains CSVs for each report:

* Report1_AreaPremis
* Report2_TopCrimes
* Report3_Monthly
* Report4_Status
* Report5_Cube

**Outputs_StarSchema/** contains CSVs for the Star Schema tables:

* Dim_Area
* Dim_Crime
* Dim_Premis
* Dim_Weapon
* Dim_Status
* Dim_Victim
* Dim_Date
* Fact_Crime

All CSVs have headers, semicolon delimiters, UTF-8 encoding, and correct data types.

---

## Power BI Integration

CSV outputs are imported into Power BI. The dashboards allow:

* Interactive filtering and slicing
* Time-series analysis
* Demographic and geographic drill-downs
* Operational monitoring via case status

The dashboards combine multiple views to give an integrated analytical perspective.

---

## Execution Instructions

**Requirements:**

* Python 3.8+
* Apache Spark 3.x
* Java 8+

Install dependencies:

```bash
pip install pyspark
```

Run the pipeline:

```bash
python main.py
```

Steps performed:

1. Load dataset
2. Build dimensional warehouse
3. Execute analytical queries
4. Export CSV reports and tables
5. Stop Spark session

---

## Scalability & Considerations

Although executed locally, the design is ready for production-grade environments:

* Cluster deployment
* Large-scale distributed processing
* CSV outputs can be replaced with Parquet
* Partitioned storage support
* Incremental ETL extensions

---

## Technical Concepts Demonstrated

* Distributed data processing with Spark
* Dimensional modeling (Star Schema)
* Fact table grain definition
* Surrogate vs business keys
* Aggregation strategies
* OLAP cube operations
* Analytical query optimization
* BI integration workflow

---

## Author

Grigoris Adamopoulos
MSc in Development & Security of Information Systems 
Athens University of Economics and Business

---
