"""Embed six visible stage lengths and identify reproducible quadrant examples."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

STAGES = ("Read/parse", "Retrieve knowledge", "Plan", "Implement/explore", "Verify", "Answer")


def representatives(points):
    selected = []
    for sx, sy in ((1,1),(-1,1),(-1,-1),(1,-1)):
        indices = np.flatnonzero((points[:,0]*sx > 0) & (points[:,1]*sy > 0))
        if len(indices):
            subset = points[indices]
            target = np.quantile(abs(subset), .75, axis=0)
            scale = np.maximum(points.std(axis=0), 1e-9)
            distance = np.linalg.norm((abs(subset)-target)/scale,axis=1)
            selected.append(indices[np.argmin(distance)])
    return selected


def plot(source, destination):
    all_rows = sorted(map(json.loads,source.read_text().splitlines()),key=lambda r:r["index"])
    if len({r["index"] for r in all_rows}) != 100 or len(all_rows)!=100:
        raise ValueError("Expected 100 distinct questions")
    rows = [r for r in all_rows if r["parse_status"]=="ok" and r["finish"]=="stop"]
    counts = np.array([[r["stage_tokens"][s] for s in STAGES] for r in rows])
    features = StandardScaler().fit_transform(np.log1p(counts))
    pca = PCA(n_components=2)
    coords = pca.fit_transform(features)
    tsne = TSNE(n_components=2,perplexity=20,method="exact",init="pca",learning_rate="auto",random_state=2026).fit_transform(features)
    tsne -= np.median(tsne,axis=0)
    fig, axes = plt.subplots(1,2,figsize=(11,5.5),layout="constrained")
    table = []
    for name,ax,points in zip(("PCA","t-SNE"),axes,(coords,tsne)):
        for correct,color,marker in [(True,"#40739e","o"),(False,"#be563e","X")]:
            selected = np.array([r["correct"]==correct for r in rows])
            ax.scatter(*points[selected].T,c=color,marker=marker,alpha=.65,s=31,label="Correct" if correct else "Incorrect")
        for k,i in enumerate(representatives(points),1):
            label = name[0]+str(k)
            ax.scatter(*points[i],s=90,facecolors="none",edgecolors="black")
            ax.annotate(label,points[i],xytext=(5,5),textcoords="offset points",fontsize=9)
            table.append((label,rows[i]["index"],rows[i]["level"],rows[i]["correct"],*counts[i]))
        ax.axhline(0,color=".8",lw=.8)
        ax.axvline(0,color=".8",lw=.8)
        ax.set_title(name)
    axes[0].set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    axes[1].set(xlabel="Embedding coordinate 1",ylabel="Embedding coordinate 2")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Six-stage solutions on MATH-500 · {len(rows)} complete trajectories")
    fig.savefig(destination)
    with destination.with_name("coordinates.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow(["math500_index","PC1","PC2","tsne1","tsne2"])
        writer.writerows((r["index"],*a,*b) for r,a,b in zip(rows,coords,tsne))
    print("Variance",pca.explained_variance_ratio_,"component weights",pca.components_.round(2))
    print("Median lengths",np.median(counts,axis=0))
    for row in table:
        print(*row)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("figure",type=Path)
    args=p.parse_args()
    plot(args.results,args.figure)
