import numpy as np
import pkg_resources
import random


# =============================================================================
lump_period  = 5
retro_beat_p = 2


# ===================================================================
def Qfit(q_in, e_in, retro):  #new
	""" 
	Preferential accretion factor lamda(q,e) from Siwek+2023 (based on simulations from Siwek+2023 and Siwek+2026) 
	"""
	if retro:
		qfac = 1.0
	else:
		from scipy.interpolate import LinearNDInterpolator
		import csv
		e = []
		q = []
		lamda = []

		with open(get_data_path() + 'qevals.csv', 'r') as file:
			csvFile = csv.reader(file)
			for lines in csvFile:
				e.append(float(lines[0]))
				q.append(float(lines[1]))
				lamda.append(float(lines[2]))

		qe = np.zeros([len(q), 2])
		qe[:,0] = q
		qe[:,1] = e
		p = LinearNDInterpolator(qe, lamda)
		qfac = p(q_in, e_in)

	return qfac
	#return (1. - (2. - ecc**2 - 2. * ecc**3)*ecc) / (1. + (2. + ecc**2) * ecc)


# Load files at startup/input to optimize series generation
# =============================================================================
def get_data_path():
	return pkg_resources.resource_filename(__name__, 'data/')


"""data_p1_l1 = np.genfromtxt(open(get_data_path() + 'q100_e002_MdotP_progL1_NFourier60_sigma10_Nt750_makeeccInputNew.dat', 'r'))
data_p2_l1 = np.genfromtxt(open(get_data_path() + 'q100_e002_MdotS_progL1_NFourier60_sigma10_Nt750_makeeccInputNew.dat', 'r'))
data_pT_l1 = np.genfromtxt(open(get_data_path() + 'q100_e002_MdotTot_progL1_NFourier60_sigma10_Nt750_makeeccInputNew.dat', 'r'))

data_p1_l5 = np.genfromtxt(open(get_data_path() + 'q100_e002_MdotP_progL5_NFourier60_sigma10_Nt750_makeeccInputNew.dat', 'r'))
data_p2_l5 = np.genfromtxt(open(get_data_path() + 'q100_e002_MdotS_progL5_NFourier60_sigma10_Nt750_makeeccInputNew.dat', 'r'))
data_pT_l5 = np.genfromtxt(open(get_data_path() + 'q100_e002_MdotTot_progL5_NFourier60_sigma10_Nt750_makeeccInputNew.dat', 'r'))"""
# =============================================================================
class AccretionSeries:
	"""For generating mock timseries of accretion rates onto equal mass binaries of a desired eccentricity
		- prograde binaries with e < 0.1 will recover additional 5-orbit features if n_orbs > 5
		- retrograde binaries with e > 0.55 will recover additional 2-orbit features if n_orbs > 2

	Parameters
	----------
	eccentricity: 
		desired binary eccentricity for accretion series (max 0.8)
	mass_ratio***
	n_modes (optional, default=20): 
		number of modes to be used in constructing the series (max 29)
	n_orbits (optional, default=10):
		number of periods to generate
	retrograde (optional, default=False): 
		whether the binary should be regarded as retrograde to the CBD (otherwise prograde assumed)

	Public attributes
	-----------------
	time      : values of the time associated with generated accretion series (in orbits)
	primary   : periodic accretion series for the primary component (in units of viscous feeding rate)
	secondary : periodic accretion series for the secondary component (in units of viscous feeding rate)
	total     : total accretion rate series onto the binary (in units of viscous feeding rate)
	"""
	def __init__(self, eccentricity:float, mass_ratio:float, n_modes:int=20, n_orbits:int=10, retrograde:bool=False):
		self.ecc = eccentricity
		self.q = mass_ratio  #new
		self.modes = n_modes
		self.orbits = n_orbits
		self.is_retro = retrograde

		if self.is_retro == True:
			data_r1_l2, data_r2_l2, data_rT_l2 = self.__load_data()
		else:
			data_p1_l1, data_p2_l1, data_pT_l1, data_p1_l5, data_p2_l5, data_pT_l5 = self.__load_data()  #new

		if n_modes > 29:
			print("error : exceeded maximum number of prograde Fourier modes (29)")
			quit()
		if eccentricity > 0.8:
			print("error : exceeded maximum eccentricity: 0.8")
			quit()
		if mass_ratio < 1.0 and retrograde==True and n_modes > 0:  #new
			print("error : accretion signal for retrograde orbit can only be modeled if q=1")
			quit()

		mode = 1
		if retrograde == False:
			if (eccentricity < 0.1) & (n_orbits >= lump_period):
				case = 'prograde_lump'
			else:
				case = 'prograde_nolump'
		else:
			if eccentricity > 0.79:
				self.ecc = 0.79
			if (eccentricity > 0.55) & (n_orbits >= retro_beat_p):
				case = 'retrograde_beat'
			else:
				case = 'retrograde_nobeat'
				mode = retro_beat_p
		self.case = case
		self.mode = mode

		if self.case == 'prograde_lump':
			self.data1 = data_p1_l5
			self.data2 = data_p2_l5
			self.dataT = data_pT_l5
		elif self.case == 'prograde_nolump':
			self.data1 = data_p1_l1
			self.data2 = data_p2_l1
			self.dataT = data_pT_l1
		else:
			self.data1 = data_r1_l2
			self.data2 = data_r2_l2
			self.dataT = data_rT_l2

		if self.case == 'prograde_lump':
			repeats = self.orbits / lump_period
		elif self.case == 'retrograde_beat':
			repeats = self.orbits / retro_beat_p
		else:
			repeats = self.orbits
		
		self.repeats = int(repeats)
		self.remainder = repeats % 1
		self.e_smpls = np.transpose(self.dataT)[:][2]
		self.nx = len(self.data1)
		self.x  = np.linspace(0.0, 2.*np.pi, self.nx)


		self.t_scan = self.__select_tscan(self.dataT)  #new


	

	# Public attributes
	# -------------------------------------------------------------------------
	@property
	def time(self):
		"""
		Gives a timeseries of the orbits associated to a signal of equivalent n_orbits
	
		: return : (ndarray) time in units of orbits for accretion rate/luminosity timeseries
		"""
		xlong = []
		for n in range(self.repeats):
			xlong.append(self.x / 2. / np.pi + n)
		xlong = np.concatenate(xlong) 
		idx = int(len(self.x) * self.remainder)
		xtra = self.x[:idx] / 2. / np.pi + self.repeats
		xlong = np.concatenate([xlong, xtra])
		if self.case == 'prograde_lump':
			return xlong * lump_period
		elif self.case == 'retrograde_beat':
			return xlong * retro_beat_p
		else:
			return xlong

	@property
	def primary(self):
		"""
		Gives approximate accretion rate timeseries on primary (in units of the viscous feeding rate).
	
		: return : (ndarray) periodic accretion rate timeseries
		"""
		dm = self.__compute_signal_mode(self.data1, self.mode)
		idx = int(len(dm) * self.remainder)
		base = np.tile(dm, self.repeats)
		return np.concatenate([base, dm[:idx]])

	@property
	def secondary(self):
		"""
		Gives approximate accretion rate timeseries on secondary (in units of the viscous feeding rate).
	
		: return : (ndarray) periodic accretion rate timeseries
		"""
		dm = self.__compute_signal_mode(self.data2, self.mode)
		idx = int(len(dm) * self.remainder)
		base = np.tile(dm, self.repeats)
		return np.concatenate([base, dm[:idx]])

	@property
	def total(self):
		"""
		Gives approximate total accretion rate timeseries onto the binary (in units of the viscous feeding rate).
	
		: return : (ndarray) periodic accretion rate timeseries
		"""
		dm = self.__compute_signal_mode(self.dataT, self.mode)
		idx = int(len(dm) * self.remainder)
		base = np.tile(dm, self.repeats)
		return np.concatenate([base, dm[:idx]])

	# Internal methods
	# -------------------------------------------------------------------------
	def __select_tscan(self, data):  #new
		t_smpls = np.transpose(data)[:][0]
		
		t_scan = t_smpls[random.randint(25, len(t_smpls)-1)]  #randomly select a value for t_scan from t_smpls
		return t_scan

	def __compute_signal_mode(self, data, m):  #new
		n = self.modes
 
		t_smpls = np.transpose(data)[:][0]
		i0 = np.where(self.t_scan <= t_smpls)[0][0]
		t1 = t_smpls[i0]
		a0 = data[i0][3]  
		f1 = data[i0][5:5+2*n]  

		fe = 2 * np.array(f1, dtype=float)

		fs = []
		
		for i in range(self.nx):
			f = a0
			for jj in range(n):
				f += fe[2*jj] * np.cos((jj+1) * self.x[i] / m) + fe[2*jj+1] * np.sin((jj+1) * self.x[i] / m)
			fs.append(f)

		return np.array(fs)


	def __load_data(self):  #new 
		if self.is_retro == True:

			#data_p1_l1 = np.genfromtxt(open(get_data_path() + 'q1_MdotP_progL1_NFourier60_sigma10P_Nt1000_makeccInput.dat','r'))
			#data_p2_l1 = np.genfromtxt(open(get_data_path() + 'q1_MdotS_progL1_NFourier60_sigma10P_Nt1000_makeccInput.dat','r'))
			#data_pT_l1 = np.genfromtxt(open(get_data_path() + 'q1_MdotTot_progL1_NFourier60_sigma10P_Nt1000_makeccInput.dat', 'r'))
			#data_p1_l5 = np.genfromtxt(open(get_data_path() + 'q1_MdotP_progL5_NFourier60_sigma10P_Nt1000_makeccInput.dat','r'))
			#data_p2_l5 = np.genfromtxt(open(get_data_path() + 'q1_MdotS_progL5_NFourier60_sigma10P_Nt1000_makeccInput.dat','r'))
			#data_pT_l5 = np.genfromtxt(open(get_data_path() + 'q1_MdotTot_progL5_NFourier60_sigma10P_Nt1000_makeccInput.dat', 'r'))
			data_r1_l2 = np.genfromtxt(open(get_data_path() + 'q1_MdotP_RetroL2_Discoe0p8_NFourier30_sigma10P_Nt1000_makeccInput.dat','r'))
			data_r2_l2 = np.genfromtxt(open(get_data_path() + 'q1_MdotS_RetroL2_Discoe0p8_NFourier30_sigma10P_Nt1000_makeccInput.dat','r'))
			data_rT_l2 = np.genfromtxt(open(get_data_path() + 'q1_MdotTot_RetroL2_Discoe0p8_NFourier30_sigma10P_Nt1000_makeccInput.dat', 'r'))
			return data_r1_l2, data_r2_l2, data_rT_l2
		else:
			# rounds q, then rounds ecc based on what q is rounded to
			pairs = {(0.45,0.35),
					(0.75,0.75),
	        		(0.65,0.45),
	        		(0.85,0.25)}  #q,e

			q_choices = [0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]  #q values -- regular and special cases
			q_rounded = min(q_choices, key=lambda c: abs(c-self.q))

			if q_rounded == 1.0:
			    e_choices = [0.0, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]  #ecc for q=1 -- includes ecc=0.02-0.04
			    e_rounded = min(e_choices, key=lambda c: abs(c-self.ecc))
			elif q_rounded in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
			    e_choices = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]  #ecc for q!=1
			    e_rounded = min(e_choices, key=lambda c: abs(c-self.ecc))
			elif q_rounded in [0.45, 0.65, 0.75, 0.85]:
			    e_choices = [0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.75, 0.8]  #ecc for q!=1 and special cases
			    e_rounded = min(e_choices, key=lambda c: abs(c-self.ecc))
			    if (q_rounded,e_rounded) not in pairs:  #can't use special case ecc if the q, ecc pair isn't a special case
			        e_choices = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]  #ecc for q!=1
			        e_rounded = min(e_choices, key=lambda c: abs(c-self.ecc))
			        q_choices = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
			        q_rounded = min(q_choices, key=lambda c: abs(c-self.q))
	        
			#convert q, ecc from x.xx format to xxx format
			q_str = f"{int(round(q_rounded * 10**2)):0{3}d}"
			e_str = f"{int(round(e_rounded * 10**2)):0{3}d}"

			file_Tot = 'q' + str(q_str)[0:3] + '_e' + str(e_str)[0:3] + '_MdotTot'
			file_P = 'q' + str(q_str)[0:3] + '_e' + str(e_str)[0:3] + '_MdotP'
			file_S = 'q' + str(q_str)[0:3] + '_e' + str(e_str)[0:3] + '_MdotS'


			data_p1_l1 = np.genfromtxt(open(get_data_path() + file_P+'_progL1_NFourier60_sigma10_Nt1000_makeeccInput.dat','r'))
			data_p2_l1 = np.genfromtxt(open(get_data_path() + file_S+'_progL1_NFourier60_sigma10_Nt1000_makeeccInput.dat','r'))
			data_pT_l1 = np.genfromtxt(open(get_data_path() + file_Tot+'_progL1_NFourier60_sigma10_Nt1000_makeeccInput.dat', 'r'))

			data_p1_l5 = np.genfromtxt(open(get_data_path() + file_P+'_progL5_NFourier60_sigma10_Nt1000_makeeccInput.dat','r'))
			data_p2_l5 = np.genfromtxt(open(get_data_path() + file_S+'_progL5_NFourier60_sigma10_Nt1000_makeeccInput.dat','r'))
			data_pT_l5 = np.genfromtxt(open(get_data_path() + file_Tot+'_progL5_NFourier60_sigma10_Nt1000_makeeccInput.dat', 'r'))

			return data_p1_l1, data_p2_l1, data_pT_l1, data_p1_l5, data_p2_l5, data_pT_l5


# Direct user callable functions
# =============================================================================
def orbits(eccentricity:float, n_modes:int=20, n_orbits:int=10, retrograde:bool=False):
	return AccretionSeries(eccentricity, n_modes=n_modes, n_orbits=n_orbits, retrograde=retrograde).time

def primary(eccentricity:float, n_modes:int=20, n_orbits:int=10, retrograde:bool=False):
	return AccretionSeries(eccentricity, n_modes=n_modes, n_orbits=n_orbits, retrograde=retrograde).primary

def secondary(eccentricity:float, n_modes:int=20, n_orbits:int=10, retrograde:bool=False):
	return AccretionSeries(eccentricity, n_modes=n_modes, n_orbits=n_orbits, retrograde=retrograde).secondary

def total(eccentricity:float, n_modes:int=20, n_orbits:int=10, retrograde:bool=False):
	return AccretionSeries(eccentricity, n_modes=n_modes, n_orbits=n_orbits, retrograde=retrograde).total


# To test script by running the module as a script: python -m binlite.accretion
#  - Generates plots to compare with Figs. 2 & 4 
#    in D'Orazio, Duffell & Tiede (2024)
#  - requires extra matplotlib dependency
# =============================================================================
if __name__ == '__main__':
	import matplotlib.pyplot as plt
	def plot_series(ax, ts):
		ax.plot(ts.time, ts.primary  , ls="--", c='tab:orange'   , lw=2, label='primary')
		ax.plot(ts.time, ts.secondary, ls="--", c='rebeccapurple', lw=2, label='secondary')
		ax.plot(ts.time, ts.total    , ls="--", c='black'        , lw=2, label='total')
		ax.xaxis.grid(True)
		ax.set_xlabel(r'Orbits')
		ax.set_ylabel(r'$\dot{M} / \dot{M}_0$')
		ax.set_title(r'e = {:.2f}, {:}'.format(ts.ecc, "Retrograde" if ts.is_retro else "Prograde"))
	for x in np.arange(0.1, 0.9, 0.2):
		print('ecc : {:.2f}'.format(x))
		fig, [ax1, ax2] = plt.subplots(1, 2, sharey=True, figsize=[8,4])
		plot_series(ax1, AccretionSeries(x, n_modes=29, n_orbits=5, retrograde=False))
		plot_series(ax2, AccretionSeries(x, n_modes=29, n_orbits=5, retrograde=True))
		for ax in [ax1, ax2]:
			ax.set_xlim([0.0, 4.0])
			ax.set_ylim([0.0, 4.0])
		plt.legend()
		plt.tight_layout()
		plt.show()
		plt.close()
	plot_series(plt.subplot(), AccretionSeries(0.01, n_modes=29, n_orbits=10, retrograde=False))
	plt.show()
