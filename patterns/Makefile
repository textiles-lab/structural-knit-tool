
all : \
	cmu_alt_bind-off.dat \
	upenn_alt_bind-off.dat \
	interlock_alt_bind-off.dat \
	jersey_alt_bind-off.dat \
	herringbone_alt_bind-off.dat \


cmu_alt_bind-off.k : cmu/kp-garter-rib_bw.png cmu/kp-garter-rib-4_bw.png cmu/kp-rib-garter-circles_bw.png cmu/kp-ribs_bw.png
	python3 ../knitout/knitout.py $^ '$@' --single-bed-interlock

upenn_alt_bind-off.k : upenn/knit_3a_miura.png upenn/knit_3b_chains.png upenn/knit_3c_columns.png upenn/knit_3d_peaks.png upenn/knit_3e_squiggles.png upenn/knit_3f_bars.png upenn/knit_3g_weave.png
	python3 ../knitout/knitout.py $^ '$@' --single-bed-interlock

herringbone_alt_bind-off.k : origami/herringbone.png
	python3 ../knitout/knitout.py $^ '$@' --single-bed-interlock --tile-to-width 200 --tile-to-height 200

interlock_alt_bind-off.k : basic/interlock.png
	python3 ../knitout/knitout.py $^ '$@' --single-bed-interlock

jersey_alt_bind-off.k : basic/jersey.png
	python3 ../knitout/knitout.py $^ '$@' --single-bed-interlock


%.dat : %.k
	~/knitout-backend-swg/knitout-to-dat.js '$<' '$@'


#keep intermediates:
.SECONDARY : 
