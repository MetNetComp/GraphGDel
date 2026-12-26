# Data, weights and artwork

GraphGDel by Ziwei Yang and Takeyuki Tamura. The [original distribution](https://github.com/MetNetComp/GraphGDel/tree/a0bf9899e21f0da9d3d0f68586fc6e5018359df0) provides the overview figure, checkpoints and input files under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figure is unchanged. The Python package reorganizes the input tables, derives undirected edges from the reaction records and supplies newly trained product models for all three networks. The MIT license applies to the software.

The source databases retain their respective terms. Protein sequences come from [KEGG](https://www.genome.jp/kegg/), metabolite structures from [MetaNetX](https://www.metanetx.org/), metabolic models from [BiGG Models](http://bigg.ucsd.edu/) and gene status labels from [MetNetComp](https://metnetcomp.github.io/database1/indexFiles/index.html).

The reviewed E. coli core inputs use the curated target structures from the DeepGDel project and supplementary structures matched to BiGG annotations. The glucose and fructose structures were corrected against the model’s InChIKeys. The source data terms also apply to this table.

For iMM904 and iML1515, the node tables combine project records with [MetaNetX/MNXref 4.5](https://www.metanetx.org/) chemical properties and cross-references, using BiGG IDs and InChIKeys. Structures were canonicalized with RDKit. MetaNetX/MNXref credits SystemsX, SIB Swiss Institute of Bioinformatics. The release provides data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) where applicable. See the source notices in [chem_prop.tsv](https://www.metanetx.org/ftp/4.5/chem_prop.tsv) and [chem_xref.tsv](https://www.metanetx.org/ftp/4.5/chem_xref.tsv) for the respective underlying database terms.
