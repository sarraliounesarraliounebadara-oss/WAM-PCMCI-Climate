#!/bin/bash
# Régénère les 10 figures du manuscrit. À lancer depuis le dossier qui contient scripts_figures_manuscrit/ et resultats_corrige/.
S=scripts_figures_manuscrit
IN=resultats_corrige
OUT=resultats
run() {   # code 139 = plantage de sortie de Python (figure déjà écrite), toléré ; toute autre erreur arrête le script
  "$@"; rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 139 ]; then echo "ERREUR ($rc) : $*"; exit $rc; fi
}
run python3 $S/fig01_domain.py --out $OUT
run python3 $S/fig02_climatology.py --out $OUT
run python3 $S/fig03_intraseasonal_spectra.py --indir $IN --out $OUT
run python3 $S/fig04_hypothesis_matrix.py --out $OUT
# Fig 10 avant Fig 5 : la Fig 5 en lit le CSV (fréquences bootstrap)
run python3 $S/fig10_synthesis.py --links $IN/pcmci_boot --links-phases $IN/pcmci_phases --boot-dir $IN/pcmci_boot --boot-thr 0.7 --out resultats_fig10
run python3 $S/fig05_edges_guinea.py --links $IN/pcmci_boot --out resultats_fig05
run python3 $S/fig05_edges_sahel_sahara.py --links $IN/pcmci_boot --out resultats_fig05
run python3 $S/fig05_causal_matrices.py --data resultats_fig05/donnees --out resultats_fig05
run python3 $S/fig06_edges_by_phase.py --links $IN/pcmci_phases --out resultats_fig06
run python3 $S/fig06_phase_heatmaps.py --data resultats_fig06/donnees --out resultats_fig06
run python3 $S/fig07_map_guinea.py --out $OUT --indir $IN
run python3 $S/fig08_map_sahel_sahara.py --out $OUT --indir $IN
run python3 $S/fig09_map_phases.py --out $OUT
echo "Terminé."
