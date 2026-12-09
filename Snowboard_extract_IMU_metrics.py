# -*- coding: utf-8 -*-
"""
Created on Mon Nov 21 17:04:52 2022

Code to examine angles provided by vicon IMUs

@author: Eric.Honert
"""
# Import Libraries
import pandas as pd
import numpy as np
from numpy import cos,sin,arctan2
import scipy
import scipy.interpolate
from scipy.integrate import cumulative_trapezoid
import scipy.signal as sig
import matplotlib.pyplot as plt
import os
# import addcopyfighandler

from IMUFunctions import filtIMUsig, askDataCheck, loadProcessingDecisions, saveProcessingDecision
from IMUFunctions import pairIMUfilesByTrial, windowToIndices, sharedTrialWindow

# Overall file path
oPath = 'Z:/Testing Segments/SnowSports/Snowboard/2024/EH_Snowboard_BurtonWrap_Perf_Dec2024/'

# Obtain IMU signals
fPath = oPath + 'IMU/'

# Sensors. Every trial in this collection is the boot plus ONE board sensor,
# and the board serial changes between subjects: 04580 on 18 trials, 03399 on
# 12 and 04116 on 11. The board is therefore identified as the sensor that is
# not the boot, rather than by matching a serial.
#
# SHANKno is empty because this collection has no shank sensor. An earlier
# version of this script took 03399 to be a shank, but 03399 is a BOARD
# sensor here - the two lists overlapped, and the shank list held 12 files
# against a loop that ran 41 times
BOOTno = '04241'
BOARDnos = ['04116','03399','04580']
SHANKno = ''

Lentries = [fName for fName in os.listdir(fPath) if fName.endswith('lowg.csv')]

# Grouped into trials so the run is delimited once and used for every sensor
[trialStems, trialFiles] = pairIMUfilesByTrial(Lentries, [BOOTno] + BOARDnos)
print(str(len(Lentries)) + ' low-g files form ' + str(len(trialStems)) + ' trials')

# Data-quality decisions recorded by previous runs. Loading these is what
# stops a trial being judged twice. Named per script: one data folder is often
# read by several scripts, and they do not judge the same thing
scriptName = 'Snowboard_IMU'
decisions = loadProcessingDecisions(fPath, scriptName)

        
bindingDat = pd.read_excel(oPath + 'QualData.xlsx', 'Qual')
bindingDat = bindingDat.iloc[:,:5].dropna()
bindingDat['Subject'] = bindingDat['Subject'].str.replace(' ', '')

# Global variables
# Filtering
gyr_cut = 1

# Debugging variables
save_on = 0

# 0 = no data check, nothing is asked or recorded
# 1 = ask only about trials with no recorded decision (the normal setting)
# 2 = re-review EVERY trial, including ones previously rejected. Use after
#     changing processing, when earlier decisions may no longer hold. This
#     mode is good for reruning files with a different threshold or examining
#     files after a different filter has been applied.
data_check = 1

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
    max_ang : list (Mx1)
        Maximum toe edge angle (deg)
    min_ang : list (Mx1)
        Maximum heel edge angle (deg)

    """
    
    max_ang = [] # toe edge for board angle 
    min_ang = []
    
    for jj in range(len(turn_idx)-1):
        roll_ang = cumulative_trapezoid(gyr_roll[turn_idx[jj]:turn_idx[jj+1]],t[turn_idx[jj]:turn_idx[jj+1]],initial=0,axis=0)
        # Remove drift
        slope = roll_ang[-1]/(len(roll_ang)-1)
        drift = (slope*np.ones([len(roll_ang)]))*(np.array(range(len(roll_ang))))
        roll_ang = roll_ang-drift
        max_ang.append(np.max(roll_ang))
        min_ang.append(abs(np.min(roll_ang)))
    
    return(max_ang,min_ang)


# Variables for first time trial segmentation
st_idx = []
en_idx = []
trial_name = []

# Biomechanical outcomes
boardAng_toe = []
boardAng_heel= []
boot_flex = []
shankAng_toe = []
shankAng_heel = []


sName = []
cName = []
TrialNo = []
Side = []
TurnTime = []

print('This script assumes that the IMU is placed on the leading/front boot')

for ii in range(len(trialStems)):
    trialStem = trialStems[ii]
    print(trialStem)
    sensorFiles = trialFiles[trialStem]

    # Cleared so that a trial failing before detection cannot be processed
    # against the previous trial's turns
    ipeaks = []
    ipeaks_up = []

    #__________________________________________________________________________
    # Work out which file is which sensor. The board serial changes between
    # subjects, so the board is whatever is not the boot and not the shank
    bootName = ''
    boardName = ''
    shankName = ''

    for mm in range(len(sensorFiles)):
        serial = sensorFiles[mm][0]
        fName = sensorFiles[mm][1]

        if serial == BOOTno:
            bootName = fName
        elif SHANKno != '' and serial == SHANKno:
            shankName = fName
        else:
            boardName = fName

    if bootName == '' or boardName == '':
        print('   missing the boot or the board sensor, skipping this trial')
        continue

    # A trial rejected in a previous run is skipped even if someone has moved
    # its files back into the main folder: the decision governs, not the
    # folder. Keyed on the TRIAL, because one window and one turn detection
    # cover every sensor the trial holds
    priorDecision = decisions.get(trialStem, '')
    if priorDecision == 'bad' and data_check != 2:
        print('   Previously excluded, skipping: ' + trialStem)
        continue

    # Extract trial information
    tmpsName = trialStem.split(sep = "-")[1]
    tmpDir = trialStem.split(sep = '-')[2] # Regular or Goofy
    tmpConfig = trialStem.split(sep = "-")[3]
    tmpTrialNo = trialStem.split(sep = "-")[4][0]

    # Import .csv
    Ldf_board = pd.read_csv(fPath + boardName,sep=',', header = 0)
    igyr_board = np.array(Ldf_board.iloc[:,5:8])
    rawTime_board = np.array(Ldf_board.iloc[:,0])

    Ldf_boot = pd.read_csv(fPath + bootName, sep = ',', header = 0)
    igyr_boot = np.array(Ldf_boot.iloc[:,5:8])
    rawTime_boot = np.array(Ldf_boot.iloc[:,0])

    # Each sensor's own elapsed time. The RAW column is kept as well, because
    # the trial window is an absolute time and the sensors neither start on
    # the same sample nor always run at the same rate - in this collection
    # the boot ranges 227-1138 Hz and the board 227-2274 Hz
    IMUtime_board = (rawTime_board - rawTime_board[0])*(1e-6)
    IMUtime_boot = (rawTime_boot - rawTime_boot[0])*(1e-6)

    if shankName != '':
        Ldf_shank = pd.read_csv(fPath + shankName, sep = ',', header = 0)
        igyr_shank = np.array(Ldf_shank.iloc[:,5:8])
        rawTime_shank = np.array(Ldf_shank.iloc[:,0])
        IMUtime_shank = (rawTime_shank - rawTime_shank[0])*(1e-6)

    # Detection signal based on the angular velocity of the snowboard shifting
    # while turning from the heel to toe edges of the snowboard
    igyr_det = filtIMUsig(igyr_board,0.5,IMUtime_board)
    igyr_det = igyr_det[:,1]

    #__________________________________________________________________________
    # Trial Segmentation: ONCE for the trial, on the board, and carried to
    # every other sensor as an absolute TIME rather than as sample indices
    trialWindow = sharedTrialWindow(fPath, trialStem, igyr_det,
                                    rawTime_board, boardName)

    [tmp_st,tmp_en] = windowToIndices(rawTime_board, trialWindow)
    [boot_st,boot_en] = windowToIndices(rawTime_boot, trialWindow)

    #__________________________________________________________________________
    # Use only the data from the pre-selected region
    IMUtime_board = IMUtime_board[tmp_st:tmp_en]
    igyr_board = igyr_board[tmp_st:tmp_en,:]
    igyr_det = igyr_det[tmp_st:tmp_en]

    IMUtime_boot = IMUtime_boot[boot_st:boot_en]
    igyr_boot = igyr_boot[boot_st:boot_en,:]

    if shankName != '':
        [shank_st,shank_en] = windowToIndices(rawTime_shank, trialWindow)
        IMUtime_shank = IMUtime_shank[shank_st:shank_en]
        igyr_shank = igyr_shank[shank_st:shank_en,:]

    igyr_board = filtIMUsig(igyr_board,gyr_cut,IMUtime_board)
    igyr_boot = filtIMUsig(igyr_boot, gyr_cut, IMUtime_boot)

    # IMU alignment: Cross correlate the boot and board signals
    # Note: This assumes that the IMU is placed on the front boot
    if tmpDir == 'Goofy': # Note: if the IMU is place on the back boot, this will need to be changed to regular
        igyr_boot = -igyr_boot

    # The two are already on the same clock, so this is a residual correction
    # rather than the alignment itself
    corr = sig.correlate(igyr_boot[:,2],igyr_board[:,1], mode = 'full')

    lags = sig.correlation_lags(len(igyr_boot[:,2]),len(igyr_board[:,1]),mode='full')

    lag = lags[np.argmax(corr)]

    if lag > 0:
        igyr_boot = igyr_boot[lag:,:]
        IMUtime_boot = IMUtime_boot[lag:]
        igyr_board = igyr_board[:-lag,:]
        IMUtime_board = IMUtime_board[:-lag]

    elif lag < 0:
        igyr_boot = igyr_boot[:lag,:]
        IMUtime_boot = IMUtime_boot[:lag]
        igyr_board = igyr_board[-lag:,:]
        IMUtime_board = IMUtime_board[-lag:]

    igyr_det = filtIMUsig(igyr_board,0.5,IMUtime_board)
    igyr_det = igyr_det[:,1]

    #__________________________________________________________________________
    # Align the shank IMU to the already aligned boot/board signals.
    # Skipped entirely when the trial has no shank sensor, which is every
    # trial in this collection: each one holds the boot plus a single board
    # sensor, and 03399 - treated as a shank by an earlier version of this
    # script - is a BOARD sensor for 12 of the trials
    if shankName != '':
        corr = sig.correlate(igyr_boot[:,2],igyr_shank[:,2], mode = 'full')
        lags = sig.correlation_lags(len(igyr_boot[:,2]),len(igyr_shank[:,2]),mode='full')
        lag = lags[np.argmax(corr)]

        if lag > 0:
            igyr_shank = igyr_shank[:-lag,:]
            IMUtime_shank = IMUtime_shank[:-lag]

        elif lag < 0:
            igyr_shank = igyr_shank[-lag:,:]
            IMUtime_shank = IMUtime_shank[-lag:]

        # quick check to make sure signals are aligned
        plt.figure(101)
        plt.clf()
        plt.plot(igyr_boot[:,2], label = 'shifted boot gyr')
        plt.plot(igyr_board[:,1], label = 'shifted board gyr')
        plt.plot(igyr_shank[:,2], label = 'shifted shank gyr')
        plt.legend(fontsize = 8)
        plt.title(trialStem)
        plt.tight_layout()
        plt.show(block = False)
        plt.pause(0.1)
        alignAnswer = askDataCheck('Do the signals align?')

        if alignAnswer is None:
            # The question was never answered, so the shank orientation is
            # unknown. Nothing is recorded and the trial is left for the
            # next run rather than processed on a guess
            print('   alignment question not answered, leaving this trial')
            plt.close('all')
            continue

        if alignAnswer == False:
            # igyr_shankSig= igyr_shank[:,2] *-1 # flip only the Z axis, if IMU placed upside down
            igyr_shankSig = igyr_shank[:,1] *-1 # flip only the Y axis, if IMU rotated clockwise

            corr = sig.correlate(igyr_boot[:,2],igyr_shankSig, mode = 'full')
            lags = sig.correlation_lags(len(igyr_boot[:,2]),len(igyr_shankSig),mode='full')
            lag = lags[np.argmax(corr)]

            if lag > 0:
                igyr_shankSig = igyr_shankSig[:-lag]
                IMUtime_shank = IMUtime_shank[:-lag]

            elif lag < 0:
                igyr_shankSig = igyr_shankSig[-lag:]
                IMUtime_shank = IMUtime_shank[-lag:]

            plt.figure(102)
            plt.clf()
            plt.plot(igyr_boot[:,2], label = 'shifted boot gyr')
            plt.plot(igyr_board[:,1], label = 'shifted board gyr')
            plt.plot(igyr_shankSig, label = 'shifted shank gyr')
            plt.legend(fontsize = 8)
            plt.title(trialStem)
            plt.tight_layout()
            plt.show(block = False)
            plt.pause(0.1)
            alignAnswer = askDataCheck('Do the signals align now?')

        plt.close('all')

    #__________________________________________________________________________
    # Turn detection
    ipeaks,_ = sig.find_peaks(igyr_det, height = 10, distance = 200) # create a function to filter out double peak detections.
    # Filter out the double peak detection.
    # Note: kk, NOT ii. This loop used to count with ii, which is the TRIAL
    # counter, so every use of ii after this point referred to whatever peak
    # the loop happened to stop on
    kk = 0
    ipeaks_up = []
    while kk < len(ipeaks)-1:
        if np.sum(igyr_det[ipeaks[kk]:ipeaks[kk+1]] < -5) > 10:
            # There is a good peak detection
            ipeaks_up.append(ipeaks[kk])
            kk = kk+1
        else:
            # There is not a good detection. Figure out which of the two peaks
            # are higher in magnitude
            if igyr_det[ipeaks[kk]] > igyr_det[ipeaks[kk+1]]:
                ipeaks_up.append(ipeaks[kk])
                kk = kk+2
            else:
                ipeaks_up.append(ipeaks[kk+1])
                kk = kk+2

    ipeaks_up = np.array(ipeaks_up, dtype = int)

    # Visualize the peak detection
    answer = True # Defaulting to true: in case data_check is 0

    if priorDecision == 'good' and data_check == 1:
        print('   Previously accepted, not asking again: ' + trialStem)
    elif data_check >= 1:
        plt.figure(103)
        plt.clf()
        plt.subplot(1,2,1)
        plt.plot(igyr_boot[:,2], label = 'shifted boot gyr')
        plt.plot(igyr_board[:,1], label = 'shifted board gyr')
        if shankName != '':
            plt.plot(igyr_shank[:,2], label = 'shifted shank gyr')
        plt.legend(fontsize = 8)
        plt.title('XCorr Check: Shifted Frames:'+str(lag))
        plt.ylabel('Angular Velocity (deg/sec)')
        plt.subplot(1,2,2)
        plt.plot(igyr_det)

        # BOTH sets are drawn: the raw detections faintly, and on top of them
        # the double-peak filtered turns the outcomes are actually computed
        # from. Showing only one of them hides what the filter is doing
        plt.plot(ipeaks,igyr_det[ipeaks],'x', color = '0.7', label = 'raw detections')
        if len(ipeaks_up) > 0:
            plt.plot(ipeaks_up,igyr_det[ipeaks_up],'bs', label = 'turns used for metrics')
        plt.legend(fontsize = 8)
        plt.title('Turn ID Check')
        plt.tight_layout()

        # Drawn before the dialog opens, so the window is not blank behind
        # the question
        plt.show(block = False)
        plt.pause(0.1)

        answer = askDataCheck()

        # Record the decision straight away, inside the loop, so a run that
        # fails later keeps every decision made so far
        if answer is not None and (priorDecision == '' or data_check == 2):
            if answer == False:
                print('   Adding trial to bad file list')
                saveProcessingDecision(fPath, scriptName, trialStem, 'bad',
                                       Subject=tmpsName, Config=tmpConfig,
                                       reason='rejected at the turn detection check')
            else:
                saveProcessingDecision(fPath, scriptName, trialStem, 'good',
                                       Subject=tmpsName, Config=tmpConfig)

        if answer == True:
            saveFolder = fPath + 'IMU_PeakDetectionPlots'
            if os.path.exists(saveFolder) == False:
                os.mkdir(saveFolder)
            # Named for the TRIAL. This used to be Lentries_board[ii] after
            # ii had been overwritten by the peak loop above, so the figure
            # was filed under another trial's name
            plt.savefig(saveFolder + '/' + trialStem + '.png')

        plt.close('all')

    if answer == True:
        print('   Estimating point estimates')
        #______________________________________________________________________
        # Find the edge angles from the gyroscope
        tmp_boardheel, tmp_boardtoe = findEdgeAng_gyr(igyr_board[:,1],IMUtime_board,ipeaks_up)
        boardAng_toe.extend(tmp_boardtoe)
        boardAng_heel.extend(tmp_boardheel)
        frontAng = bindingDat[bindingDat.Subject == tmpsName].reset_index()['FrontBindingAngle'][0] * np.pi/180 # convert to radians

        for jj in range(len(ipeaks_up)-1):
            igyr_boardTrim = igyr_board[ipeaks_up[jj]:ipeaks_up[jj+1], :]

            # Rotate the Board to the angle of the boot
            # Note: positive rotation for goofy, negative for regular
            if tmpDir == 'Regular':
                rotZ = np.array([[cos(-frontAng),-sin(-frontAng),0], [sin(-frontAng),cos(-frontAng),0], [0,0,1]])
            else:
                rotZ = np.array([[cos(frontAng),-sin(frontAng),0], [sin(frontAng),cos(frontAng),0], [0,0,1]])

            igyr_boardRot = (rotZ @ igyr_boardTrim.T).T

            tmp_boardang=cumulative_trapezoid(igyr_boardRot[:, 1], IMUtime_board[ipeaks_up[jj]:ipeaks_up[jj+1]], initial = 0, axis = 0)
            tmp_bootang =cumulative_trapezoid(igyr_boot[ipeaks_up[jj]:ipeaks_up[jj+1], 2], IMUtime_boot[ipeaks_up[jj]:ipeaks_up[jj+1]], initial = 0, axis = 0)

            # Remove drift
            slope_board = tmp_boardang[-1]/(len(tmp_boardang)-1)
            drift_board = (slope_board*np.ones([len(tmp_boardang)]))*(np.array(range(len(tmp_boardang))))
            tmp_boardang = tmp_boardang-drift_board


            slope_boot = tmp_bootang[-1]/(len(tmp_bootang)-1)
            drift_boot = (slope_boot*np.ones([len(tmp_bootang)]))*(np.array(range(len(tmp_bootang))))
            tmp_bootang = tmp_bootang-drift_boot

            tmp_boot_flex = tmp_bootang-tmp_boardang
            boot_flex.append(abs(np.min(tmp_boot_flex)))


            ## add shank metrics
            # shankAng_toe =
            # shankAng_heel =

            TurnTime.append(IMUtime_board[ipeaks_up[jj+1]]-IMUtime_board[ipeaks_up[jj]])


        # Appending names

        sName = sName + [tmpsName]*len(tmp_boardtoe)
        cName = cName + [tmpConfig]*len(tmp_boardtoe)
        TrialNo = TrialNo + [tmpTrialNo]*len(tmp_boardtoe)

# Save the outcome metrics
outcomes = pd.DataFrame({'Subject':list(sName),'Config':list(cName),'Order':list(TrialNo), 'TurnTime':list(TurnTime),
                         'BoardAngle_ToeTurns':list(boardAng_toe), 'BoardAngle_HeelTurns':list(boardAng_heel), 
                         # 'ShankAngle_ToeTurns':list(shankAng_toe), 'ShankAngle_HeelTurns':list(shankAng_heel), 
                         'BootFlex':list(boot_flex)})  



if save_on == 1 and data_check < 2:
    # Note: written fresh each run, never appended. Appending duplicates every
    # row when a study is re-processed after more data has been collected.
    outcomes.to_csv(fPath+'0_IMUOutcomes.csv', header=True, index = False)
