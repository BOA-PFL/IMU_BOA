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

from IMUFunctions import (filtIMUsig, askDataCheck, loadProcessingDecisions, saveProcessingDecision, 
                          pairIMUfilesByTrial, windowToIndices, sharedTrialWindow)

# Obtain IMU signals
fPath = 'Z:/Testing Segments/SnowSports/Ski/2025/2025_Mech_AlpineRace/IMU/'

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

# Both skis are instrumented and the serial is the only thing separating
# the two files of a trial
RIMUno = '04580'
LIMUno = '04241'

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

# Both skis are instrumented, so each trial is TWO low-g files that differ
# only in the serial. Grouping them into trials is what lets the run be
# delimited once and used for both feet
[trialStems, trialFiles] = pairIMUfilesByTrial(Lentries, [LIMUno, RIMUno])

bothFeet = 0
oneFoot = 0
for ii in range(len(trialStems)):
    if len(trialFiles[trialStems[ii]]) == 2:
        bothFeet = bothFeet + 1
    else:
        oneFoot = oneFoot + 1

print(str(len(Lentries)) + ' low-g files form ' + str(len(trialStems)) + ' trials')
print('   ' + str(bothFeet) + ' with both feet, ' + str(oneFoot) + ' with one')
if oneFoot > 0:
    print('   a trial with one foot is still processed, delimited on the foot present:')
    for ii in range(len(trialStems)):
        if len(trialFiles[trialStems[ii]]) < 2:
            print('      ' + trialStems[ii])


for ii in range(len(trialStems)):
    trialStem = trialStems[ii]
    print(trialStem)
    footFiles = trialFiles[trialStem]

    # Both feet are read before anything is cropped: the window is chosen on
    # one foot and applied to the other, so both have to be in hand first
    footData = []

    for jj in range(len(footFiles)):
        serial = footFiles[jj][0]
        fName = footFiles[jj][1]

        Ldf = pd.read_csv(fPath + fName,sep=',', header = 0)
        igyr = np.array(Ldf.iloc[:,5:8])
        rawTime = np.array(Ldf.iloc[:,0])

        # Each sensor's own elapsed time, for filtering and integration. The
        # RAW column is kept as well: the shared window is an absolute time,
        # and the two sensors do not start on the same sample
        IMUtime = (rawTime - rawTime[0])*(1e-6)

        if serial == RIMUno:
            # For the right gyro, invert the roll
            print('   Right IMU: ' + fName)
            igyr[:,2] = -igyr[:,2]
        else:
            print('   Left IMU:  ' + fName)

        # Filtered on the FULL signal and cropped afterwards, so the filter
        # never sees an edge where the trial window happens to fall
        igyrDet = filtIMUsig(igyr,0.5,IMUtime)
        igyrDet = igyrDet[:,2]

        foot = {}
        foot['serial'] = serial
        foot['fileName'] = fName
        foot['gyro'] = igyr
        foot['detect'] = igyrDet
        foot['time'] = IMUtime
        foot['rawTime'] = rawTime
        footData.append(foot)

    #__________________________________________________________________________
    # Trial Segmentation: ONCE for the trial, not once per foot
    # The window is chosen on the right ski where there is one. That is the
    # sensor the script already singles out, and the one whose roll is
    # inverted, so the trace shown is the one turn detection will run on
    delimitIdx = 0
    for jj in range(len(footData)):
        if footData[jj]['serial'] == RIMUno:
            delimitIdx = jj

    delimitFoot = footData[delimitIdx]
    trialWindow = sharedTrialWindow(fPath, trialStem, delimitFoot['detect'],
                                    delimitFoot['rawTime'], delimitFoot['fileName'])

    for jj in range(len(footData)):
        serial = footData[jj]['serial']
        fName = footData[jj]['fileName']

        # Cleared so that a trial failing before detection cannot be
        # processed against the previous foot's turns
        ipeaks = []

        # A trial rejected in a previous run is skipped even if someone has
        # moved its files back into the main folder: the decision governs,
        # not the folder. Kept per FILE, so one bad foot does not discard the
        # other, and so decisions recorded before this change still apply
        priorDecision = decisions.get(fName, '')
        if priorDecision == 'bad' and data_check != 2:
            print('   Previously excluded, skipping: ' + fName)
            continue

        # Extract trial information
        tmpsName = fName.split(sep = "-")[1]
        tmpConfig = fName.split(sep = "-")[2]
        tmpTrialNo = fName.split(sep = "-")[3][0]

        #______________________________________________________________________
        # The one window, mapped onto this sensor's own samples by time
        [TS,TE] = windowToIndices(footData[jj]['rawTime'], trialWindow)
        IMUtime = footData[jj]['time'][TS:TE]
        igyr = footData[jj]['gyro'][TS:TE,:]
        igyr_det = footData[jj]['detect'][TS:TE]

        #______________________________________________________________________
        # Turn segmentation: Find when the turn is happening
        ipeaks,_ = sig.find_peaks(igyr_det, height = 15, distance = 300)
        # Visualize the peak detection
        answer = True # Defaulting to true: in case data_check is 0

        if priorDecision == 'good' and data_check == 1:
            print('   Previously accepted, not asking again: ' + fName)
        elif data_check >= 1:
            # Numbered and cleared, so each foot reuses this window rather
            # than opening a new one
            plt.figure(101)
            plt.clf()
            plt.plot(igyr_det)
            plt.plot(ipeaks,igyr_det[ipeaks],'bs', label = 'Turn detected')
            plt.ylabel('Turn detection signal [deg/s]')
            plt.xlabel('Frame')
            plt.title(fName)
            plt.legend(fontsize = 8)
            plt.tight_layout()

            # Drawn before the dialog opens, so the window is not blank
            # behind the question
            plt.show(block = False)
            plt.pause(0.1)

            answer = askDataCheck()

            # Record the decision straight away, inside the loop, so a run
            # that fails later keeps every decision made so far. Nothing is
            # moved: the low-g and high-g files both stay put, and this
            # record is what keeps the trial out of the next run
            if answer is not None and (priorDecision == '' or data_check == 2):
                if answer == False:
                    print('   Adding file to bad file list')
                    saveProcessingDecision(fPath, scriptName, fName, 'bad',
                                           Subject=tmpsName, Config=tmpConfig,
                                           reason='rejected at the turn detection check')
                else:
                    saveProcessingDecision(fPath, scriptName, fName, 'good',
                                           Subject=tmpsName, Config=tmpConfig)

            plt.close('all')

        if answer == True:
            print('   Estimating point estimates')
            #__________________________________________________________________
            # Find the edge angles from the gyroscope
            igyr = filtIMUsig(igyr,gyr_cut,IMUtime)
            tmp_edge_dwn,tmp_edge_up,tmp_RAD_dwn,tmp_edgeangt_dwn_gyr = findEdgeAng_gyr(igyr[:,2],IMUtime,ipeaks)
            edgeang_dwn_gyr.extend(tmp_edge_dwn)
            edgeang_up_gyr.extend(tmp_edge_up)
            RAD_dwn.extend(tmp_RAD_dwn)
            edgeangt_dwn_gyr.extend(tmp_edgeangt_dwn_gyr)

            # Appending names
            if serial == RIMUno:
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


if save_on == 1 and data_check < 2:
    # Note: written fresh each run, never appended. Appending duplicates every
    # row when a study is re-processed after more data has been collected.
    outcomes.to_csv(fPath+'0_IMUOutcomes.csv', header=True, index = False)

