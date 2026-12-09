# Phase 1 - code of member H only (copied unchanged from phase1.py / Phase1_cells.ipynb)
# Each block starts with the task and the cell numbers it came from in Phase1_cells.ipynb.
# '# %%' separates cells, so you can paste a block into Colab cell by cell.
# This file is a study copy. It will not run alone: it needs variables made by the other members' tasks:
#   - imports (cell 0) -> M, T06
#   - df, dev, test, train, valid, seed, dup_group -> A, T03 / T04
#   - clean(), prepare(), subset(), newnum, unum -> M
#   - preprocessor(), supervised(), folds, gridc, clsresults, regresults, options -> A, T18 / T21 / T22 / T23
# Order below = order in the full notebook, so the dependencies among your own tasks hold.

##############################################################################
# T07 - EDA setup and missing values   (cells 60-71)
##############################################################################
# %%
import matplotlib.pyplot as plt
import seaborn
# %%
colors = ["tab:orange", "tab:blue"]
a = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
months = {}
for i in range(12):
    months[a[i]] = i + 1
# %%
eda = dev.copy()
eda["total_nights"] = eda["StaysInWeekendNights"] + eda["StaysInWeekNights"]
eda["month_num"] = eda["ArrivalDateMonth"].apply(lambda b: months[b])
ndev = len(eda)
nhotel = eda["hotel"].value_counts()
print("development rows:", ndev, "| Resort:", nhotel["Resort"], "| City:", nhotel["City"])
# %%
def missing(table):
    rows = []
    for col in h1colums:
        for h in ["Resort", "City"]:
            part = table[table["hotel"] == h]
            unknown = part[col].isnull().sum()
            nulltext = 0
            if part.dtypes[col] == object:
                unknown = unknown + (part[col] == "Undefined").sum()
                nulltext = (part[col] == "NULL").sum()
            rows.append({"column": col, "hotel": h, "rows": len(part),
                         "unknown": unknown, "unknown %": 100 * unknown / len(part),
                         "NULL": nulltext, "NULL %": 100 * nulltext / len(part)})
    return pd.DataFrame(rows)
# %%
miss = missing(eda)
a = miss[(miss["unknown"] > 0) | (miss["NULL"] > 0)].round(3)
a
# %%
unknowncols = ["Meal", "Country", "Children", "MarketSegment", "DistributionChannel"]
nullcols = ["Agent", "Company"]
unknownpct = pd.DataFrame(index=unknowncols)
nullpct = pd.DataFrame(index=nullcols)
for h in ["Resort", "City"]:
    part = eda[eda["hotel"] == h]
    unknownpct[h] = [100 * (part[c].isnull() | (part[c] == "Undefined")).mean() for c in unknowncols]
    nullpct[h] = [100 * (part[c] == "NULL").mean() for c in nullcols]
# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
unknownpct.plot(kind="bar", ax=axes[0], rot=0, color=colors)
axes[0].set_ylabel("% of the hotel's development rows")
axes[0].set_title("F01 A. Unknown values (NaN or 'Undefined'); exact counts in the table above")
nullpct.plot(kind="bar", ax=axes[1], rot=0, color=colors)
axes[1].set_ylabel("% of the hotel's development rows")
axes[1].set_title(f"F01 B. 'NULL' = not applicable (n = {ndev})")
plt.show()
# %%
flags = pd.DataFrame({
    "Country unknown": eda["Country"].isnull(),
    "Children unknown": eda["Children"].isnull(),
    "Meal Undefined": eda["Meal"] == "Undefined",
    "Agent NULL": eda["Agent"] == "NULL",
    "Company NULL": eda["Company"] == "NULL",
}).astype(int)
cocounts = pd.DataFrame(0, index=flags.columns, columns=flags.columns)
for a in flags.columns:
    for b in flags.columns:
        cocounts.loc[a, b] = ((flags[a] == 1) & (flags[b] == 1)).sum()
together = cocounts.astype(float)
for col in flags.columns:
    together.loc[col] = 100 * cocounts.loc[col] / cocounts.loc[col, col]
together = together.round(1)
together
# %%
def compare(mask, a, b):
    rows = []
    for x, part in [(a, eda[mask]), (b, eda[~mask])]:
        rows.append({"group": x, "rows": len(part),
                     "canceled %": 100 * part["IsCanceled"].mean(),
                     "ADR median": part["ADR"].median(),
                     "City share %": 100 * (part["hotel"] == "City").mean()})
    return pd.DataFrame(rows)
# %%
groups = pd.concat([
    compare(eda["Country"].isnull(), "Country unknown", "Country known"),
    compare(eda["Agent"] == "NULL", "no agent", "agent given"),
    compare(eda["Meal"] == "Undefined", "Meal Undefined", "Meal defined"),
]).round(2)
groups
# %%
for h in ["Resort", "City"]:
    part = eda[eda["hotel"] == h]
    unknown = part["Country"].isnull()
    print(h, "| Country unknown:", unknown.sum(), "rows, canceled %:", round(100 * part.loc[unknown, "IsCanceled"].mean(), 2),
          "| Country known canceled %:", round(100 * part.loc[~unknown, "IsCanceled"].mean(), 2))
# %%
plotgroups = groups.iloc[:4]
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
seaborn.heatmap(together, cmap="Blues", ax=axes[0])
axes[0].set_title("F02 A. % of rows with the row flag that also have the column flag")
axes[1].bar(plotgroups["group"], plotgroups["canceled %"], color=["tab:red", "tab:gray", "tab:red", "tab:gray"])
axes[1].set_ylabel("canceled bookings (%)")
axes[1].set_title("F02 B. Cancellation: affected vs not affected")
axes[2].bar(plotgroups["group"], plotgroups["ADR median"], color=["tab:red", "tab:gray", "tab:red", "tab:gray"])
axes[2].set_ylabel("median ADR (currency per night)")
axes[2].set_title(f"F02 C. Median ADR: affected vs not affected (n = {ndev})")
plt.show()

##############################################################################
# T08 - EDA distributions and extreme values   (cells 72-79)
##############################################################################
# %%
def skew(x):
    m = x.mean()
    return ((x - m) ** 3).mean() / ((x - m) ** 2).mean() ** 1.5
# %%
f03 = {"LeadTime": "days", "ADR": "currency per night", "StaysInWeekNights": "nights",
            "StaysInWeekendNights": "nights", "Adults": "persons", "TotalOfSpecialRequests": "requests",
            "DaysInWaitingList": "days", "PreviousCancellations": "bookings"}
rows = []
for col in f03:
    rows.append({"feature": col, "unit": f03[col], "skew": skew(eda[col]),
                 "% zeros": 100 * (eda[col] == 0).mean(), "median": eda[col].median(),
                 "99th percentile": eda[col].quantile(0.99), "max": eda[col].max()})
a = pd.DataFrame(rows).round(2)
a
# %%
fig, b = plt.subplots(2, 4, figsize=(18, 8))
a = list(f03)
for k in range(8):
    col = a[k]
    ax = b[k // 4, k % 4]
    values = eda[col]
    if col == "ADR":
        values = values[values < 1000]
    ax.hist(values, bins=50, color="tab:blue")
    ax.set_xlabel(f"{col} ({f03[col]})")
    ax.set_ylabel("bookings")
    ax.set_title(f"F03 {col}: skew {skew(eda[col]):.2f}, zeros {100 * (eda[col] == 0).mean():.1f}%")
plt.show()
# %%
leadlog = np.log(eda["LeadTime"] + 1)
print("LeadTime skew:", round(skew(eda["LeadTime"]), 2), "| after log(x + 1):", round(skew(leadlog), 2))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(eda["LeadTime"], bins=50)
axes[0].set_xlabel("LeadTime (days)")
axes[0].set_title("F03 LeadTime")
axes[1].hist(leadlog, bins=50)
axes[1].set_xlabel("log(LeadTime + 1)")
axes[1].set_title("F03 LeadTime after the log transform")
plt.show()
# %%
f04 = {"LeadTime": "days", "ADR": "currency per night", "total_nights": "nights", "Adults": "persons"}
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
k = 0
for col in f04:
    resort = eda.loc[eda["hotel"] == "Resort", col]
    city = eda.loc[eda["hotel"] == "City", col]
    if col == "ADR":
        resort = resort[resort < 1000]
        city = city[city < 1000]
    axes[k].boxplot([resort, city])
    axes[k].set_ylabel(f"{col} ({f04[col]})")
    axes[k].set_title(f"F04 {col}: 1 = Resort, 2 = City")
    k = k + 1
plt.show()
# %%
iqrrows = []
for col in f04:
    for h in ["Resort", "City"]:
        values = eda.loc[eda["hotel"] == h, col]
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        upper = q3 + 1.5 * (q3 - q1)
        iqrrows.append({"feature": col, "hotel": h, "Q1": q1, "median": values.median(), "Q3": q3,
                         "upper limit": upper, "rows above": (values > upper).sum(),
                         "% above": 100 * (values > upper).mean(), "max": values.max()})
a = pd.DataFrame(iqrrows).round(2)
a
# %%
a = ["record_id", "hotel", "LeadTime", "ADR", "total_nights", "Adults", "Children", "Babies",
           "MarketSegment", "CustomerType", "IsCanceled"]
parts = []
for x, y, z, p in [("highest ADR", "ADR", True, 3), ("lowest ADR", "ADR", False, 2),
                                ("longest LeadTime", "LeadTime", True, 3), ("most nights", "total_nights", True, 3),
                                ("most adults", "Adults", True, 3)]:
    part = eda.sort_values(y, ascending=not z).head(p)[a].copy()
    part["reason"] = x
    parts.append(part)
b = pd.concat(parts)
b
# %%
bigparty = eda[eda["Adults"] >= 10]
print("development rows with 10 or more adults:", len(bigparty))
bigparty[["record_id", "hotel", "Adults", "MarketSegment", "IsCanceled"]]

##############################################################################
# T09 - EDA categories and cancellation   (cells 80-83)
##############################################################################
# %%
a = ["Meal", "MarketSegment", "CustomerType", "DepositType", "ReservedRoomType", "Country", "Agent"]
cardrows = []
for col in a:
    share = eda[col].fillna("unknown").value_counts() / len(eda)
    cardrows.append({"feature": col, "categories": len(share),
                      "categories < 1%": (share < 0.01).sum(),
                      "rows in categories < 1% (%)": 100 * share[share < 0.01].sum(),
                      "top category": share.index[0], "top share %": 100 * share.iloc[0]})
b = pd.DataFrame(cardrows).round(2)
b
# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
a = ["Meal", "MarketSegment", "CustomerType", "DepositType"]
for k in range(4):
    col = a[k]
    ax = axes[k // 3, k % 3]
    share = 100 * eda[col].value_counts() / len(eda)
    b = ["tab:red" if y < 1 else "tab:blue" for y in share.values]
    share.plot(kind="bar", ax=ax, rot=0, color=b)
    ax.set_ylabel("% of development bookings")
    ax.set_title(f"F05 {col} ({len(share)} categories, red = below 1%)")
for ax, col in [(axes[1, 1], "Country"), (axes[1, 2], "Agent")]:
    share = 100 * eda[col].fillna("unknown").value_counts() / len(eda)
    x = range(1, len(share) + 1)
    ax.plot(x, share.values, label=col)
    ax.plot([1, len(share)], [1, 1], color="tab:red", label="1% of rows")
    ax.set_xlabel(f"{col} categories ranked by frequency")
    ax.set_ylabel("% of development bookings")
    ax.set_title(f"F05 {col}: {len(share)} categories")
    ax.legend()
plt.show()
# %%
rows = []
for h in ["Resort", "City", "both"]:
    part = eda if h == "both" else eda[eda["hotel"] == h]
    rows.append({"rows": len(part), "canceled": part["IsCanceled"].sum(),
                 "canceled %": 100 * part["IsCanceled"].mean(),
                 "ADR mean": part["ADR"].mean(), "ADR median": part["ADR"].median(),
                 "ADR std": part["ADR"].std(),
                 "ADR IQR": part["ADR"].quantile(0.75) - part["ADR"].quantile(0.25)})
f06 = pd.DataFrame(rows, index=["Resort", "City", "both"]).round(2)
f06
# %%
order = ["Resort", "City"]
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].bar(order, f06.loc[order, "canceled %"], color=colors)
axes[0].plot(order, [f06.loc["both", "canceled %"]] * 2, color="black", label="both hotels")
axes[0].set_ylabel("canceled bookings (%)")
axes[0].set_title("F06 A. Cancellation by hotel (group sizes in the table)")
axes[0].legend()
for k in range(2):
    adr = eda.loc[eda["hotel"] == order[k], "ADR"]
    axes[1].hist(adr[adr < 400], bins=80, alpha=0.5, color=colors[k], label=f"{order[k]} (n={len(adr)})")
axes[1].set_xlabel("ADR (currency per night), values below 400")
axes[1].set_ylabel("bookings")
axes[1].set_title("F06 B. ADR distribution by hotel")
axes[1].legend()
for k in range(2):
    a = [eda.loc[(eda["hotel"] == order[k]) & (eda["month_num"] == b), "ADR"].median() for b in range(1, 13)]
    axes[2].plot(range(1, 13), a, color=colors[k], label=order[k])
axes[2].set_xlabel("arrival month (1 = January)")
axes[2].set_ylabel("median ADR (currency per night)")
axes[2].set_title(f"F06 C. Median ADR by arrival month (n = {ndev})")
axes[2].legend()
plt.show()

##############################################################################
# T10 - EDA relationships and time   (cells 84-94)
##############################################################################
# %%
a = ["IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
             "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "IsRepeatedGuest",
             "PreviousCancellations", "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList", "ADR",
             "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
corr = eda[a].corr()
# %%
fig, ax = plt.subplots(figsize=(12, 10))
seaborn.heatmap(corr, cmap="RdBu_r", ax=ax)
ax.set_title(f"F07a - Pearson correlation (n = {ndev}; IsCanceled and ADR shown for description only)")
plt.show()
# %%
def pairs(corr11, a=6):
    rows = []
    cols = list(corr11.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rows.append({"pair": cols[i] + " / " + cols[j], "r": corr11.iloc[i, j], "abs r": abs(corr11.iloc[i, j])})
    return pd.DataFrame(rows).sort_values("abs r", ascending=False).head(a).round(3)
# %%
pairs(corr)
# %%
from pandas.plotting import scatter_matrix
# %%
a = ["LeadTime", "ADR", "StaysInWeekNights", "StaysInWeekendNights"]
_, b = train_test_split(eda[a], test_size=2000, random_state=seed)
scatter_matrix(b, figsize=(11, 10), alpha=0.25)
plt.show()
# %%
print("strong: week vs weekend nights | Pearson", round(corr.loc["StaysInWeekNights", "StaysInWeekendNights"], 3))
print("weak: LeadTime vs ADR | Pearson", round(corr.loc["LeadTime", "ADR"], 3))
leadlabels = ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]
a = pd.cut(eda["LeadTime"], bins=[-1, 7, 30, 90, 180, 365, 800], labels=leadlabels)
rows = []
for b in leadlabels:
    row = {"LeadTime (days)": b}
    for h in ["Resort", "City"]:
        row[h + " median ADR"] = eda.loc[(a == b) & (eda["hotel"] == h), "ADR"].median()
    rows.append(row)
pd.DataFrame(rows).round(1)
# %%
eda["arrival_ym"] = eda["ArrivalDateYear"].astype(str) + "-" + eda["month_num"].astype(str).str.zfill(2)
ymonths = sorted(eda["arrival_ym"].unique())
rows = []
for a in ymonths:
    row = {}
    for h in ["Resort", "City", "both"]:
        part = eda[eda["arrival_ym"] == a]
        if h != "both":
            part = part[part["hotel"] == h]
        row[h + " bookings"] = len(part)
        row[h + " canceled %"] = 100 * part["IsCanceled"].mean()
    rows.append(row)
monthly = pd.DataFrame(rows, index=ymonths)
# %%
segments = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"]
rows = []
for b in segments:
    row = {}
    for h in ["Resort", "City", "both"]:
        part = eda[eda["MarketSegment"] == b]
        if h != "both":
            part = part[part["hotel"] == h]
        row[h + " rows"] = len(part)
        row[h + " canceled %"] = 100 * part["IsCanceled"].mean()
    rows.append(row)
segtable = pd.DataFrame(rows, index=segments).round(1)
segtable
# %%
fig, axes = plt.subplots(1, 3, figsize=(19, 5))
x = range(len(ymonths))
for k in range(2):
    axes[0].plot(x, monthly[order[k] + " bookings"], color=colors[k], label=order[k])
    axes[1].plot(x, monthly[order[k] + " canceled %"], color=colors[k], label=order[k])
axes[0].plot(x, monthly["both bookings"], color="black", label="both hotels")
axes[1].plot(x, monthly["both canceled %"], color="black", label="both hotels")
for ax in axes[:2]:
    ax.set_xlabel(f"arrival month (0 = {ymonths[0]}, {len(ymonths) - 1} = {ymonths[-1]})")
    ax.legend()
axes[0].set_ylabel("bookings arriving in the month")
axes[0].set_title("F08 A. Bookings per arrival month")
axes[1].set_ylabel("canceled (%)")
axes[1].set_title("F08 B. Cancellation per arrival month")
segtable[["Resort canceled %", "City canceled %", "both canceled %"]].plot(kind="bar", ax=axes[2], rot=0,
                                                                               color=colors + ["gray"])
axes[2].set_ylabel("canceled (%)")
axes[2].set_title(f"F08 C. Cancellation by market segment (n = {ndev})")
plt.show()
# %%
a = abs(monthly["both canceled %"] - monthly["Resort canceled %"])
b = abs(monthly["both canceled %"] - monthly["City canceled %"])
print("largest monthly gap combined vs Resort:", round(a.max(), 1), "points | combined vs City:", round(b.max(), 1), "points")
print("busiest month - Resort:", monthly["Resort bookings"].sort_values().index[-1], "| City:", monthly["City bookings"].sort_values().index[-1])

##############################################################################
# T11 - leakage and the three input lists   (cells 95-113)
##############################################################################
# %%
leak = dev.copy()
# %%
def rate(values):
    rows = []
    for v in sorted(values.dropna().unique()):
        mask = values == v
        rows.append({"value": v, "rows": mask.sum(), "canceled %": round(100 * leak.loc[mask, "IsCanceled"].mean(), 2)})
    return pd.DataFrame(rows)
# %%
rate(leak["ReservationStatus"])
# %%
arrivaltext = (leak["ArrivalDateYear"].astype(str) + "-" + leak["ArrivalDateMonth"].apply(lambda a: months[a]).astype(str).str.zfill(2)
                + "-" + leak["ArrivalDateDayOfMonth"].astype(str).str.zfill(2))
status = leak["ReservationStatusDate"].copy()
status[leak["ReservationStatusDate"] < arrivaltext] = "1 before arrival"
status[leak["ReservationStatusDate"] == arrivaltext] = "2 on arrival day"
status[leak["ReservationStatusDate"] > arrivaltext] = "3 after arrival"
rate(status)
# %%
rate(leak["RequiredCarParkingSpaces"])
# %%
rate(leak["ReservedRoomType"] != leak["AssignedRoomType"])
# %%
rate(leak["DepositType"])
# %%
nonrefund = leak[leak["DepositType"] == "Non Refund"]
print("Non Refund rows:", len(nonrefund))
print("from Portugal (PRT): %.1f %%" % (100 * (nonrefund["Country"] == "PRT").mean()))
print(nonrefund["MarketSegment"].value_counts().head(3))
# %%
rate(leak["BookingChanges"].apply(lambda a: min(a, 3)))
# %%
rate(leak["DaysInWaitingList"] > 0)
# %%
rate(leak["TotalOfSpecialRequests"])
# %%
basenum = ["LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
                   "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
                   "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled", "TotalOfSpecialRequests"]
basecat = ["hotel", "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
                       "DistributionChannel", "ReservedRoomType", "Agent", "Company", "CustomerType"]
numeric = basenum
categorical = basecat
regnum = basenum + ["DaysInWaitingList"]
regcat = basecat
a = ["LeadTime", "ArrivalDateWeekNumber", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
               "Babies", "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled", "TotalOfSpecialRequests"]
b = ["Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType", "CustomerType"]
# %%
clsin = numeric + categorical
regin = regnum + regcat
cluin = a + b
# %%
x = {
    "record_id": "identifier, no information about the booking",
    "dup_group": "identifier, used only to keep duplicates together",
    "IsCanceled": "classification target",
    "ADR": "regression target; computed from lodging transactions, not known at booking",
    "ReservationStatus": "outcome: Canceled/No-Show always have IsCanceled = 1 (leak 1)",
    "ReservationStatusDate": "outcome: status date before arrival means canceled (leak 2)",
    "RequiredCarParkingSpaces": "0 % canceled when a space is required, reveals the outcome (leak 3)",
    "AssignedRoomType": "assigned at check-in; a changed room is almost never canceled (leak 4)",
    "DepositType": "computed from later payments; Non Refund is almost always canceled (leak 5)",
    "BookingChanges": "counted until check-in or cancellation, grows after booking",
    "DaysInWaitingList": "known only when the booking is confirmed; allowed for retrospective ADR regression only",
    "Agent": "kept for supervised tasks; ID with hundreds of levels, kept out of clustering",
    "Company": "kept for supervised tasks; ID, mostly NULL, kept out of clustering",
    "Country": "kept for supervised tasks with a caveat; kept out of clustering (171 levels)",
    "hotel": "kept for supervised tasks; kept out of clustering so it can describe clusters later",
    "ArrivalDateYear": "kept for supervised tasks; kept out of clustering (only describes the data window)",
    "ArrivalDateDayOfMonth": "kept for supervised tasks; not a customer profile trait",
}
# %%
rows = []
for col in dev.columns:
    y = "yes" if col in clsin else "no"
    z = "yes" if col in regin else "no"
    if col == "IsCanceled":
        y = "target"
    if col == "ADR":
        z = "target"
    rows.append({"column": col, "classification (IsCanceled)": y, "regression (ADR)": z,
                 "clustering": "yes" if col in cluin else "no",
                 "reason": x.get(col, "booking-time field")})
matrix = pd.DataFrame(rows)
matrix.to_csv("outputs/tables/eligibility_matrix.csv", index=False)
matrix
# %%
banned = ["record_id", "dup_group", "ReservationStatus", "ReservationStatusDate",
                        "AssignedRoomType", "BookingChanges", "DepositType", "RequiredCarParkingSpaces"]
for col in banned + ["IsCanceled", "ADR"]:
    assert col not in clsin and col not in regin and col not in cluin
assert "DaysInWaitingList" not in clsin
for col in ["Agent", "Company", "Country", "hotel", "DaysInWaitingList"]:
    assert col not in cluin
print("classification inputs:", len(clsin), "| regression inputs:", len(regin), "| clustering inputs:", len(cluin))
# %%
inputs = dev[clsin]
target = dev["IsCanceled"]
inputs2 = dev[regin]
target2 = dev["ADR"]
xclu = dev[cluin]
mapping = pd.DataFrame({"row": np.arange(len(dev)), "record_id": dev["record_id"]})
# %%
for a in [target, inputs2, target2, xclu, mapping]:
    assert (a.index == inputs.index).all()
print("X_cls", inputs.shape, "| y_cancel", target.shape, "| X_reg", inputs2.shape, "| y_adr", target2.shape, "| X_clu", xclu.shape)
# %%
b = pd.DataFrame({
    "task": ["classification"] * len(clsin) + ["regression"] * len(regin) + ["clustering"] * len(cluin),
    "feature": clsin + regin + cluin,
})
mapping.to_csv("outputs/tables/dev_row_to_record_id.csv", index=False)
b["task"].value_counts()

##############################################################################
# T25 - grid reports F20 and F21   (cells 225-229)
##############################################################################
# %%
fig, axes = plt.subplots(1, 2, figsize=(18, 5))
for ax, table, a in [(axes[0], clsresults, "F20 Classification: macro F1 (higher is better)"),
                         (axes[1], regresults, "F20 Regression: MAE per night (lower is better)")]:
    labels = [f"{x}/{y[:3]}/{z}" for x, y, z in zip(table["imputer"], table["scaler"], table["min_frequency"])]
    for b in range(3):
        ax.scatter(labels, table[f"fold {b}"], s=15, color="gray")
    ax.plot(labels, table["mean"], marker="o", color="tab:blue", label="mean of 3 folds (gray = single folds)")
    ax.set_xlabel("configuration imputer / scaler / min_frequency, sorted by rank")
    ax.set_title(a)
    ax.legend()
plt.show()
# %%
heattables = {}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, table, options1, name in [(axes[0], clsresults, options, "classification macro F1"),
                                 (axes[1], regresults, roptions, "regression MAE")]:
    part = table[table["imputer"] == options1[0]]
    heat = pd.DataFrame(index=["StandardScaler", "MinMaxScaler"], columns=[0.001, 0.01], dtype=float)
    for a, b, x in zip(part["scaler"], part["min_frequency"], part["mean"]):
        heat.loc[a, b] = x
    heattables[name] = heat.round(4)
    seaborn.heatmap(heat, cmap="Greens", ax=ax)
    ax.set_xlabel("min_frequency (rare-category threshold)")
    ax.set_ylabel("scaler")
    ax.set_title(f"F21 {name} (imputer fixed at its best level: {options1[0]})")
plt.show()
print(heattables["classification macro F1"])
print(heattables["regression MAE"])
# %%
def practical(table, a, b):
    best1 = table.iloc[0]
    rows = []
    for x, y in [("runner-up", table.iloc[1]), ("worst", table.iloc[-1])]:
        diffs = [b * (best1[f"fold {k}"] - y[f"fold {k}"]) for k in range(3)]
        rows.append({"task": a, "compared with": x, "mean difference": sum(diffs) / 3,
                     "winner better in folds": sum(z > 0 for z in diffs), "std of winner": best1["std"]})
    return rows
# %%
pd.DataFrame(practical(clsresults, "classification (F1)", 1) + practical(regresults, "regression (MAE)", -1)).round(4)
# %%
effects = []
for a, table in [("classification macro F1", clsresults), ("regression MAE", regresults)]:
    for param in ["imputer", "scaler", "min_frequency"]:
        for level in table[param].unique():
            effects.append({"task": a, "parameter": param, "level": level,
                            "mean score": table.loc[table[param] == level, "mean"].mean()})
pd.DataFrame(effects).round(4)

##############################################################################
# T26 - comparing the three feature sets   (cells 230-231)
##############################################################################
# %%
setrows = []
for task, options1 in [("cls", options), ("reg", roptions)]:
    for setname in ["h1colums", "engineered", "reduced"]:
        pipe = supervised(task, setname, options1[0], options1[1], options1[2])
        if task == "cls":
            scores = cross_val_score(pipe, grid, grid["IsCanceled"], cv=folds, scoring="f1_macro")
        else:
            scores = -cross_val_score(pipe, grid, grid["ADR"], cv=rfolds, scoring="neg_mean_absolute_error")
        a, b = subset(task, setname)
        setrows.append({"task": task, "feature set": setname, "inputs": len(a) + len(b),
                         "fold 0": scores[0], "fold 1": scores[1], "fold 2": scores[2],
                         "mean": scores.mean(), "std": scores.std()})
settable = pd.DataFrame(setrows)
settable.round(4)
# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, task, a in [(axes[0], "cls", "macro F1 (higher is better)"), (axes[1], "reg", "MAE per night (lower is better)")]:
    part = settable[settable["task"] == task]
    for b in range(3):
        ax.scatter(part["feature set"], part[f"fold {b}"], s=15, color="gray")
    ax.plot(part["feature set"], part["mean"], marker="o", color="tab:blue", label="mean of 3 folds (gray = single folds)")
    ax.set_ylabel(a)
    ax.set_title("F22 " + ("Classification" if task == "cls" else "Regression") + f" (n = {len(grid)}, same folds)")
    ax.legend()
plt.show()

##############################################################################
# T27 - tracing records through the pipeline   (cells 232-244)
##############################################################################
# %%
team = 0
traceseed = 2026 + team
# %%
tnum, tcat = subset("cls", "engineered")
tracer = preprocessor(tnum, tcat, options[0], options[1], options[2])
tracer.fit(trainprep)
_, b = train_test_split(dev, test_size=3, random_state=traceseed)
traced = b["record_id"].tolist()
# %%
tracerows = pd.concat([dev[dev["record_id"] == rid] for rid in traced]).reset_index().drop("index", axis=1)
a = tracerows["StaysInWeekendNights"] + tracerows["StaysInWeekNights"]
unusual = (tracerows["Country"].isnull() | tracerows["Children"].isnull() | (tracerows["Meal"] == "Undefined")
           | (tracerows["ADR"] <= 0) | (a == 0) | (tracerows["Adults"] > 4))
print("TRACE_SEED =", traceseed, "| seeded records:", traced, "| unusual among them:", unusual.sum())
if unusual.sum() == 0:
    x = dev[(dev["StaysInWeekendNights"] + dev["StaysInWeekNights"]) == 0]
    _, y = train_test_split(x, test_size=1, random_state=traceseed)
    extra = y["record_id"].iloc[0]
    traced.append(extra)
    print("none is unusual, so a zero-night booking is added:", extra)
tracerows = pd.concat([dev[dev["record_id"] == rid] for rid in traced]).reset_index().drop("index", axis=1)
# %%
showcols = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
             "MarketSegment", "Agent", "Company", "ArrivalDateMonth"]
rawtrace = rawrows(traced, showcols)
typed = tracerows[showcols].copy()
typed.index = traced
cleaned = clean(tracerows)[showcols]
cleaned.index = traced
engineered = prepare(tracerows)
engineered.index = traced
pd.concat({"1 raw": rawtrace, "2 typed": typed.astype(object), "3 cleaned": cleaned.astype(object)})
# %%
engineered[newnum + newcat]
# %%
timputer = SimpleImputer(strategy=options[0]).fit(trainprep[tnum])
if options[1] == "standard":
    tracescaler = StandardScaler()
else:
    tracescaler = MinMaxScaler()
tracescaler.fit(timputer.transform(trainprep[tnum]))
stepimpute = timputer.transform(engineered[tnum])
stepscale = tracescaler.transform(stepimpute)
out = tracer.transform(prepare(tracerows))
nnum = len(tnum)
assert abs(out[:, :nnum] - stepscale).max() < 1e-9
# %%
steps = []
for i in range(len(traced)):
    for j in range(nnum):
        steps.append({"record_id": traced[i], "feature": tnum[j], "engineered": engineered[tnum[j]].iloc[i],
                              "after impute": stepimpute[i, j], "after scale": stepscale[i, j]})
steps = pd.DataFrame(steps)
a = ["LeadTime", "total_nights", "weekend_share", "lead_time_x_city", "total_guests"]
steps[steps["feature"].apply(lambda b: b in a)].round(4)
# %%
a = tracer.get_feature_names_out()[nnum:]
encoded = {}
for i in range(len(traced)):
    encoded[traced[i]] = [b for b, x in zip(a, out[i, nnum:]) if x != 0]
    print(traced[i], "->", encoded[traced[i]])
# %%
tracelong = []
for rid in traced:
    for col in showcols:
        tracelong.append({"record_id": rid, "stage": "1 raw", "feature": col, "value": rawtrace.loc[rid, col]})
        tracelong.append({"record_id": rid, "stage": "2 typed", "feature": col, "value": typed.loc[rid, col]})
        tracelong.append({"record_id": rid, "stage": "3 cleaned", "feature": col, "value": cleaned.loc[rid, col]})
    for col in newnum + newcat:
        tracelong.append({"record_id": rid, "stage": "4 engineered", "feature": col, "value": engineered.loc[rid, col]})
    part = steps[steps["record_id"] == rid]
    for col, b, x in zip(part["feature"], part["after impute"], part["after scale"]):
        tracelong.append({"record_id": rid, "stage": "5 imputed", "feature": col, "value": b})
        tracelong.append({"record_id": rid, "stage": "6 scaled", "feature": col, "value": x})
    for a in encoded[rid]:
        tracelong.append({"record_id": rid, "stage": "6 encoded (one-hot = 1)", "feature": a, "value": 1})
tracetable = pd.DataFrame(tracelong)
tracetable["value"] = tracetable["value"].astype(str)
tracetable.to_csv("outputs/tables/trace_table.csv", index=False)
print("trace table rows:", len(tracetable), "| records:", len(tracetable["record_id"].unique()))
# %%
zerocopy = tracerows.iloc[[0]].copy()
zerocopy["StaysInWeekendNights"] = 0
zerocopy["StaysInWeekNights"] = 0
j = tnum.index("weekend_share")
known = trainprep["weekend_share"].dropna()
if options[0] == "mean":
    handfill = known.sum() / len(known)
else:
    handfill = known.median()
pipelinefill = timputer.transform(prepare(zerocopy)[tnum])[0, j]
print("[imputation]", options[0], "of", len(known), "training values =", round(handfill, 6), "| pipeline:", round(pipelinefill, 6))
assert abs(handfill - pipelinefill) < 1e-9
# %%
ratioid = [rid for rid in traced if engineered.loc[rid, "total_nights"] > 0][0]
we = engineered.loc[ratioid, "StaysInWeekendNights"]
wk = engineered.loc[ratioid, "StaysInWeekNights"]
handratio = we / (we + wk)
print("[ratio]", ratioid, ":", we, "/ (", we, "+", wk, ") =", round(handratio, 6), "| add_features:", round(engineered.loc[ratioid, "weekend_share"], 6))
assert abs(handratio - engineered.loc[ratioid, "weekend_share"]) < 1e-9
# %%
j = tnum.index("LeadTime")
x = tracerows.loc[0, "LeadTime"]
lead = trainprep["LeadTime"]
if options[1] == "standard":
    mean = lead.mean()
    std = ((lead - mean) ** 2).mean() ** 0.5
    handscaled = (x - mean) / std
    print("[scaled]", traced[0], "LeadTime: (", x, "-", round(mean, 4), ") /", round(std, 4), "=", round(handscaled, 6))
else:
    handscaled = (x - lead.min()) / (lead.max() - lead.min())
    print("[scaled]", traced[0], "LeadTime: (", x, "-", lead.min(), ") / (", lead.max(), "-", lead.min(), ") =", round(handscaled, 6))
print("pipeline gives:", round(out[0, j], 6))
assert abs(handscaled - out[0, j]) < 1e-9
# %%
print("LeadTime mean learned from train_df only:", round(train["LeadTime"].mean(), 4))
print("from all development rows:", round(dev["LeadTime"].mean(), 4), "<- validation rows would shape their own scaling")
print("from valid_df alone:", round(valid["LeadTime"].mean(), 4), "<- validation rows would get a different ruler from the model's")

##############################################################################
# T28 - fit / transform display and the final checks   (cells 245-248)
##############################################################################
# %%
a = banned + ["IsCanceled", "ADR"]
outnames = list(tracer.get_feature_names_out())
regnum1, regcat1 = subset("reg", "engineered")
b = preprocessor(regnum1, regcat1, roptions[0], roptions[1], roptions[2]).fit(trainprep)
x = set(tnum + tcat + regnum1 + regcat1 + unum + ucat)
# %%
clsout = tracer.transform(validprep)
regout = b.transform(validprep)
unsupout = ub.transform(valid)
otherfit = preprocessor(tnum, tcat, options[0], options[1], options[2])
z, _ = train_test_split(train, test_size=0.5, random_state=seed)
otherfit.fit(prepare(z))
unseenout = tracer.transform(prepare(newrows))
# %%
y = {
    "X_cls and y_cancel have the same rows": (inputs.index == target.index).all(),
    "X_reg and y_adr have the same rows": (inputs2.index == target2.index).all(),
    "dev and test ids are disjoint": set(devids).isdisjoint(set(testids)),
    "dev + test = 119,390 ids": len(set(devids) | set(testids)) == 119390,
    "train and valid ids disjoint, no dup_group split": set(trainids).isdisjoint(set(validids)) and set(train["dup_group"]).isdisjoint(set(valid["dup_group"])),
    "classification output has no missing value": pd.DataFrame(clsout).isnull().sum().sum() == 0,
    "regression output has no missing value": pd.DataFrame(regout).isnull().sum().sum() == 0,
    "unsupervised output has no missing value": pd.DataFrame(unsupout).isnull().sum().sum() == 0,
    "numeric column order identical across fits": list(otherfit.get_feature_names_out()[:nnum]) == outnames[:nnum],
    "transform keeps the fitted column count": clsout.shape[1] == len(outnames),
    "no forbidden column among the inputs": x.isdisjoint(set(a)),
    "ADR not an input of classification, IsCanceled not an input of regression": "ADR" not in tnum + tcat and "IsCanceled" not in regnum1 + regcat1,
    "unseen country/agent transformed with no missing value": pd.DataFrame(unseenout).isnull().sum().sum() == 0,
    "unseen country goes to Country_infrequent": unseenout[0, outnames.index("cat__Country_infrequent_sklearn")] == 1,
}
checktable = pd.Series(y, name="passed")
assert checktable.all()
checktable
# %%
a = pd.DataFrame({
    "rows": [len(h1) + len(h2), len(dev), len(devprep), len(devprep),
             clsout.shape[0], regout.shape[0], unsupout.shape[0]],
    "columns": [h1.shape[1], dev.shape[1], devprep.shape[1], len(tnum + tcat),
                clsout.shape[1], regout.shape[1], unsupout.shape[1]],
}, index=["raw files (H1 + H2)", "development rows after the split", "after cleaning + engineered features",
          "classification inputs (engineered set)", "classification encoded + scaled (valid rows)",
          "regression encoded + scaled (valid rows)", "unsupervised representation B (valid rows)"])
a
