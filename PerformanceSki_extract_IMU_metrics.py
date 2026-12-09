# -*- coding: utf-8 -*-
"""
Created on Mon Nov 21 17:04:52 2022

Code to examine angles provided by vicon IMUs

@author: Eric.Honert
"""
# Import Libraries
import pandas as pd
import numpy as np
import scipy
import scipy.interpolate
from scipy.integrate import cumulative_trapezoid as cumtrapz
import scipy.signal as sig
import matplotlib.pyplot as plt
import os
import addcopyfighandler
from tkinter import messagebox

from IMUFunctions import delimitTrialIMU, filtIMUsig, askDataCheck, loadProcessingDecisions, saveProcessingDecision

# Obtain IMU signals
fPath = 'Z:/Testing Segments/Snow Performance/2025_Mech_AlpineRace/IMU/'

# Global variables
# Filtering
gyr_cut = 6

# Debugging variables
save_on = 0

# 0 = no data check, nothing is asked or recorded
# 1 = ask only about trials with no recorded decision (the normal setting)
# 2 = re-review EVERY trial, including ones previously rejected. Use after
#     changing processing, when earlier decisions may no longer hold. This
#     mode is good for reruning files with a different threshold or examining
#     files after a different filter has been applied.
data_check = 1

# Data-quality decisions recorded by previous runs. Loading these is what
# stops a trial being judged twice. Named per script: one data folder is often
# read by several scripts, and they do not judge the same thing
scriptName = 'Ski_IMU'
decisions = loadProcessingDecisions(fPath, scriptName)

RIMUno = '04580'

# Functions
def findEdgeAng_gyr(gyr_roll,t,turn_idx):
    """
    Using the gyroscope, compute the maximum edge angles by integrating the
    roll angular velocity and use a linear correction to account for
    integration drift

    Parameters
    ----------
    gyr_roll : numpy array (Nx1)
        Roll angular velocity (deg/sec)
    t : numpy array (Nx1)
        time (sec)
    turn_idx : numpy array (Mx1)
        turn indicies

    Returns
    -------
    edgeang_dwn : list (Mx1)
        Maximum downhill ski edge angle (deg)
    edgeang_up : list (Mx1)
        Maximum uphill ski edge angle (deg)
    rate_edgeang_dwn : list (Mx1)
        Average anuglar velocity while attaining to maximum downhill edge angle (deg/sec)        
    timePeak : list (Mx1)
        Time to maximum downhill edge angle (sec)

    """
    
    edgeang_dwn = []
    rate_edgeang_dwn = []
    timePeak = []
    edgeang_up = []
    
    # Provide interpolation variable for debugging purposes
    intp_var = np.zeros((101,len(turn_idx)-1))
    
    # Loop through all of the turns and integrate the roll angular velocity
    for jj in range(len(turn_idx)-1):
        roll_angvel = gyr_roll[turn_idx[jj]:turn_idx[jj+1]]
        t_turn = t[turn_idx[jj]:turn_idx[jj+1]]
        roll_ang = cumtrapz(roll_angvel,t[turn_idx[jj]:turn_idx[jj+1]],initial=0,axis=0)
        # Remove integration drift
        slope = roll_ang[-1]/(len(roll_ang)-1)
        drift = (slope*np.ones([len(roll_ang)]))*(np.array(range(len(roll_ang))))
        roll_ang = roll_ang-drift
        # Store the max edge angles
        edgeang_dwn.append(np.max(roll_ang))
        edgeang_up.append(abs(np.min(roll_ang)))
        # Time to peak edge angle
        idx = np.argmax(roll_ang)
        timePeak.append(t_turn[idx]-t_turn[0])
        # Average rate to get to peak edge angle
        rate_edgeang_dwn.append(np.mean(roll_angvel[0:idx]))
        
        # Store the interpolated time-continous for debugging purposes
        f = scipy.interpolate.interp1d(np.arange(0,len(roll_ang)),roll_ang)
        intp_var[:,jj] = f(np.linspace(0,len(roll_ang)-1,101))
        
    
    return(edgeang_dwn,edgeang_up,rate_edgeang_dwn,timePeak)


# Variables for first time trial segmentation
st_idx = []
en_idx = []
trial_name = []

# Biomechanical outcomes
edgeang_dwn_gyr = []
RAD_dwn = [] # Rate of angle development
edgeangt_dwn_gyr = []
edgeang_up_gyr = []

sName = []
cName = []
TrialNo = []
Side = []
TurnTime = []
   
# High and Low G accelerometers: note that the gyro is in the low G file
Hentries = [fName for fName in os.listdir(fPath) if fName.endswith('highg.csv')]
Lentries = [fName for fName in os.listdir(fPath) if fName.endswith('lowg.csv')]


for ii in range(len(Lentries)):
    # Grab the .csv files
    print(Lentries[ii])
    # Clear the previous trial's cyclic detections. They are assigned
    # inside conditionals, so a trial that skips a detection would keep
    # the last trial's events and be processed against them silently.
    ipeaks = []

    # A trial rejected in a previous run is skipped even if someone has moved
    # its files back into the main folder: the decision governs, not the folder
    priorDecision = decisions.get(Lentries[ii], '')
    if priorDecision == 'bad' and data_check != 2:
        print('Previously excluded, skipping: ' + Lentries[ii])
        continue

    # Extract trial information
    tmpsName = Lentries[ii].split(sep = "-")[1]
    tmpConfig = Lentries[ii].split(sep = "-")[2]
    tmpTrialNo = Lentries[ii].split(sep = "-")[3][0]
    
    Ldf = pd.read_csv(fPath + Lentries[ii],sep=',', header = 0)
    igyr = np.array(Ldf.iloc[:,5:8])
    IMUtime = np.array(Ldf.iloc[:,0])
    # Convert the time
    IMUtime = (IMUtime - IMUtime[0])*(1e-6)
    
    if Lentries[ii].count(RIMUno):
        # For the right gyro, invert the roll
        print('Right IMU')
        igyr[:,2] = -igyr[:,2] 
    
    igyr_det = filtIMUsig(igyr,0.5,IMUtime)
    igyr_det = igyr_det[:,2]
        
    #__________________________________________________________________________
    # Trial Segmentation
    if os.path.exists(fPath+Lentries[ii]+'TrialSeg.npy'):
        # Load the trial segmentation
        trial_segment = np.load(fPath+Lentries[ii]+'TrialSeg.npy', allow_pickle =True)
    else:
        # Segment the trial based on the gyroscope deteciton signal
        trial_segment = delimitTrialIMU(igyr_det)
        # Save the trial segmentation
        np.save(fPath+Lentries[ii]+'TrialSeg.npy',trial_segment)
    #__________________________________________________________________________
    # Use only the data from the pre-selected region
    TS = int(trial_segment[0]); TE = int(trial_segment[1])
    IMUtime = IMUtime[TS:TE]
    igyr = igyr[TS:TE,:]
    igyr_det = igyr_det[TS:TE]
    
    #__________________________________________________________________________
    # Turn segmentation: Find when the turn is happening
    ipeaks,_ = sig.find_peaks(igyr_det, height = 15, distance = 300)
    # Visualize the peak detection
    answer = True # Defaulting to true: in case data_check is 0

    if priorDecision == 'good' and data_check == 1:
        print('Previously accepted, not asking again: ' + Lentries[ii])
    elif data_check >= 1:
        # Numbered and cleared, so each trial reuses this window rather than
        # opening a new one. A bare plt.figure() opened a fresh window every
        # trial and nothing ever closed them
        plt.figure(101)
        plt.clf()
        plt.plot(igyr_det)
        plt.plot(ipeaks,igyr_det[ipeaks],'bs', label = 'Turn detected')
        plt.ylabel('Turn detection signal [deg/s]')
        plt.xlabel('Frame')
        plt.title(Lentries[ii])
        plt.legend(fontsize = 8)
        plt.tight_layout()

        # Drawn before the dialog opens, so the window is not blank behind
        # the question
        plt.show(block = False)
        plt.pause(0.1)

        answer = askDataCheck()

        # Record the decision straight away, inside the loop, so a run
        # that fails later keeps every decision made so far. Nothing is
        # moved: the low-g and high-g files both stay put, and this record
        # is what keeps the trial out of the next run
        if answer is not None and (priorDecision == '' or data_check == 2):
            if answer == False:
                print('Adding file to bad file list')
                saveProcessingDecision(fPath, scriptName, Lentries[ii], 'bad',
                                       Subject=tmpsName, Config=tmpConfig,
                                       reason='rejected at the turn detection check')
            else:
                saveProcessingDecision(fPath, scriptName, Lentries[ii], 'good',
                                       Subject=tmpsName, Config=tmpConfig)

        plt.close('all')

    if answer == True:
        print('Estimating point estimates')
        #______________________________________________________________________
        # Find the edge angles from the gyroscope
        igyr = filtIMUsig(igyr,gyr_cut,IMUtime)
        tmp_edge_dwn,tmp_edge_up,tmp_RAD_dwn,tmp_edgeangt_dwn_gyr = findEdgeAng_gyr(igyr[:,2],IMUtime,ipeaks)
        edgeang_dwn_gyr.extend(tmp_edge_dwn)
        edgeang_up_gyr.extend(tmp_edge_up)
        RAD_dwn.extend(tmp_RAD_dwn)
        edgeangt_dwn_gyr.extend(tmp_edgeangt_dwn_gyr)
        
        # Appending names
        if Lentries[ii].count(RIMUno):
            Side = Side + ['R']*len(tmp_edge_dwn)
        else:
            Side = Side + ['L']*len(tmp_edge_dwn)
        sName = sName + [tmpsName]*len(tmp_edge_dwn)
        cName = cName + [tmpConfig]*len(tmp_edge_dwn)
        TrialNo = TrialNo + [tmpTrialNo]*len(tmp_edge_dwn)
        

# Save the outcome metrics
outcomes = pd.DataFrame({'Subject':list(sName),'Config':list(cName),'Order':list(TrialNo),'Side': list(Side),
                                 'edgeang_dwn_gyr':list(edgeang_dwn_gyr), 'edgeang_up_gyr':list(edgeang_up_gyr),
                                 'RAD_dwn':list(RAD_dwn), 'edgeangt_dwn_gyr':list(edgeangt_dwn_gyr)
                                 })  

outfileName = fPath+'0_IMUOutcomes.csv'
if save_on == 1:
    outcomes.to_csv(outfileName, header=True, index = False)

