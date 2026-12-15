# -*- coding: utf-8 -*-
"""
Shared functions for IMU-based biomechanical analyses. These functions
are used across multiple IMU processing scripts.

@author: Eric.Honert
"""

import os
from datetime import datetime
import pandas as pd
import numpy as np
from numpy import cos, sin, arctan2
import scipy
import scipy.interpolate
import scipy.signal as sig
from scipy.integrate import cumulative_trapezoid as cumtrapz
import matplotlib.pyplot as plt


def filtIMUsig(sig_in, cut, t):
    """
    Filter 3 axes of an IMU signal (X,Y,Z) with a 2nd order butterworth filter
    at the specified cut-off frequency

    Parameters
    ----------
    sig_in : numpy array (Nx3)
        acceleration or gyroscope signal
    cut : float
        cut-off frequency
    t : numpy array
        time (sec)

    Returns
    -------
    sig_out : numpy array (Nx3)
        filtered signal at the specified cut-off frequency

    """
    # Set up a 2nd order low pass buttworth filter
    freq = 1/np.mean(np.diff(t))
    w = cut / (freq / 2) # Normalize the frequency
    b, a = sig.butter(2, w, 'low')
    # Filter the IMU signals
    sig_out = np.array([sig.filtfilt(b, a, sig_in[:,jj]) for jj in range(3)]).T
    return(sig_out)

def delimitTrialIMU(SegSig):
    """
    Function to crop the data using interactive ginput selection

    Parameters
    ----------
    SegSig : numpy array or list
        The signal that will be plotted to allow for segmentation

    Returns
    -------
    segidx : array
        Segmentation indices (start and end)

    """
    print('Select 2 points: the start and end of the trial')
    fig, ax = plt.subplots()
    ax.plot(SegSig, label = 'Segmenting Signal')
    fig.legend()
    pts = np.asarray(plt.ginput(2, timeout=40))
    plt.close()
    segidx = pts[:,0]
    return(segidx)

def pairIMUfilesByTrial(entries, serials):
    """
    Group a folder's IMU files into trials, one entry per sensor.

    A collection that instruments both feet writes one file per foot per
    trial, and the two differ only in the serial block. A plain loop over the
    folder treats them as unrelated files, which means the same run is
    delimited twice - once per foot - and the two picks then disagree.

    Files are grouped on the name with the serial block removed, NOT on the
    recording timestamp. That distinction matters: in the alpine race
    collection the timestamp in the file name is not the recording time
    (files named 13 s apart hold raw clocks 800 s apart), though it does
    agree within a pair.

    Parameters
    ----------
    entries : list of str
        File names, typically every low-g file in the folder.
    serials : list of str
        Sensor serials to look for, e.g. ['04241','04580']. The order given
        here is the order each trial's files are returned in.

    Returns
    -------
    trialStems : list of str
        Trial names, sorted, with the serial block removed.
    trialFiles : dict
        Trial name -> list of [serial, fileName], ordered as `serials`. A
        trial that is missing a sensor gets a shorter list rather than being
        dropped, so a single-foot trial is still processed.

    """
    grouped = {}

    for ii in range(len(entries)):
        fName = entries[ii]

        if '_TS-' not in fName:
            print('No serial block in ' + fName + ', leaving it out')
            continue

        stem = fName.split('_TS-')[0]
        tail = fName.split('_TS-')[1]
        serial = tail.split('_')[0]

        if serial not in serials:
            print('Unexpected serial ' + serial + ' in ' + fName + ', leaving it out')
            continue

        if stem not in grouped:
            grouped[stem] = {}
        grouped[stem][serial] = fName

    trialStems = sorted(grouped.keys())
    trialFiles = {}

    for ii in range(len(trialStems)):
        stem = trialStems[ii]
        ordered = []
        for jj in range(len(serials)):
            serial = serials[jj]
            if serial in grouped[stem]:
                ordered.append([serial, grouped[stem][serial]])
        trialFiles[stem] = ordered

    return([trialStems, trialFiles])

def indexFilesByTrial(entries):
    """
    Key a list of IMU files by trial name, so one can be looked up.

    A trial is usually written as several files - a low-g and a high-g file
    per sensor, and one sensor per body location. Scripts routinely walk one
    of those lists and read the others at the same POSITION, which is only
    correct while every list holds the same trials in the same order. One
    missing or extra file shifts every trial after it, and the script then
    fuses one trial's low-g with another trial's high-g without complaint.

    Looking a file up by the trial's name cannot do that. A trial missing its
    partner file is reported by name instead of silently borrowing another
    trial's.

    Note that this keys ONE list, so pass the high-g and the low-g files
    separately. pairIMUfilesByTrial groups several SENSORS of one trial and
    expects a single file per sensor, which is a different job.

    Parameters
    ----------
    entries : list
        File names, all of one kind, e.g. every low-g file for one sensor

    Returns
    -------
    byTrial : dict
        Trial name with the serial block removed -> file name. A trial with
        more than one matching file is mapped to '', since there is no way to
        tell which was meant

    """
    byTrial = {}

    for ii in range(len(entries)):
        fName = entries[ii]

        if '_TS-' not in fName:
            print('No serial block in ' + fName + ', leaving it out')
            continue

        trialStem = fName.split('_TS-')[0]

        if trialStem in byTrial:
            print('More than one file for ' + trialStem + ', so none is used')
            byTrial[trialStem] = ''
        else:
            byTrial[trialStem] = fName

    return(byTrial)

def windowToIndices(rawTime, trialWindow):
    """
    Map a trial window given in absolute time onto one sensor's own samples.

    The window is carried between feet as a TIME rather than as a pair of
    sample indices, because indices are not interchangeable between two
    sensors. Measured on the alpine race collection, 38 paired trials:

      - the two sensors start within about 0.2 s of each other, not on the
        same sample
      - one trial was recorded at double the sample rate on the left foot,
        where a shared index would be wrong by a factor of two
      - but on the absolute clock the two feet line up to within 0.16 s on
        every pair, by cross-correlation of the gyroscope activity envelope

    So absolute time is the thing the two sensors agree about, and a sample
    index is not.

    Parameters
    ----------
    rawTime : numpy array (Nx1)
        This sensor's raw timestamp column in microseconds, with no offset
        removed. It must be the raw column, since the window is absolute.
    trialWindow : list
        [startTime, endTime] in absolute seconds.

    Returns
    -------
    TS : int
        First sample of the window for this sensor.
    TE : int
        Last sample of the window for this sensor.

    """
    timeSec = rawTime*(1e-6)

    TS = int(np.searchsorted(timeSec, trialWindow[0]))
    TE = int(np.searchsorted(timeSec, trialWindow[1]))

    # Clipped rather than allowed to run off the end. The two sensors do not
    # start or stop at the same instant, so a window picked on one foot can
    # reach a little past the other foot's recording
    clipped = 0
    if TS < 0:
        TS = 0
        clipped = 1
    if TE > len(timeSec):
        TE = len(timeSec)
        clipped = 1
    if clipped == 1:
        print('   trial window reached past this sensor, clipped to its recording')

    if TE <= TS:
        raise ValueError('The trial window does not overlap this sensor at '
                         'all, so there is nothing to process. The two '
                         'sensors are meant to record the same run: check '
                         'that these two files really are the same trial.')

    return([TS, TE])

def sharedTrialWindow(FilePath, trialStem, segSig, segRawTime, legacyName = ''):
    """
    Choose a trial window once and reuse it for every sensor in the trial.

    Both skis are instrumented and both record the same run, so the start and
    end of the run belong to the TRIAL, not to a file. Delimiting per file
    asks for the same run twice and the two answers then disagree: in the
    alpine race collection the existing per-file picks differ by a median of
    1.3 s at the start, which is roughly half a turn.

    The window is stored as ABSOLUTE times rather than sample indices, so it
    can be mapped onto a sensor that started at a different instant or ran at
    a different sample rate. See windowToIndices for the measurements behind
    that choice.

    Parameters
    ----------
    FilePath : str
        Folder holding the IMU files. The window is saved here so it travels
        with the data rather than with the script.
    trialStem : str
        Trial name with the serial block removed, used as the save key.
    segSig : numpy array (Nx1)
        Signal plotted for the selection, from the sensor being delimited.
    segRawTime : numpy array (Nx1)
        That sensor's raw timestamp column in microseconds, used to turn the
        chosen sample indices into absolute times.
    legacyName : str, optional
        File name of an older per-file window to convert instead of asking
        again. This lets a folder that was already delimited file by file be
        reused rather than re-picked by hand.

    Returns
    -------
    trialWindow : list
        [startTime, endTime] in absolute seconds.

    """
    savePath = FilePath + trialStem + '_TrialSeg.npy'
    timeSec = segRawTime*(1e-6)

    if os.path.exists(savePath) == True:
        saved = np.load(savePath, allow_pickle = True)
        trialWindow = [float(saved[0]), float(saved[1])]
        return(trialWindow)

    # An older run delimited each file separately. That pick is still a valid
    # window, so it is converted rather than thrown away and asked for again
    legacyPath = FilePath + legacyName + 'TrialSeg.npy'
    if legacyName != '' and os.path.exists(legacyPath) == True:
        legacy = np.load(legacyPath, allow_pickle = True)
        startIdx = int(legacy[0])
        endIdx = int(legacy[1])

        if startIdx < 0:
            startIdx = 0
        if endIdx > len(timeSec) - 1:
            endIdx = len(timeSec) - 1

        trialWindow = [timeSec[startIdx], timeSec[endIdx]]
        np.save(savePath, np.array(trialWindow))
        print('   trial window carried over from the existing per-file pick')
        return(trialWindow)

    segidx = delimitTrialIMU(segSig)

    # delimitTrialIMU times out after 40 s. A partial selection must not be
    # saved: the window is written once and then loaded silently on every
    # later run, so a window nobody chose would quietly crop every trial
    # afterwards. Same reasoning as askDataCheck returning None
    if len(segidx) < 2:
        raise RuntimeError('The trial window was not selected for ' + trialStem +
                           ', so nothing has been saved. The selection times '
                           'out after 40 s: run again and click the start and '
                           'the end of the run.')

    startIdx = int(segidx[0])
    endIdx = int(segidx[1])

    if startIdx < 0:
        startIdx = 0
    if endIdx > len(timeSec) - 1:
        endIdx = len(timeSec) - 1

    trialWindow = [timeSec[startIdx], timeSec[endIdx]]
    np.save(savePath, np.array(trialWindow))
    return(trialWindow)

def resampleToReference(refTime, sigTime, sigDat):
    """
    Put one sensor's signal onto another sensor's sample times.

    Two sensors recording the same trial are not switched on at the same
    instant - one is usually started after the other - and they need not run
    at the same sample rate. Sample jj therefore means a different moment in
    each file, and an index found on one sensor cannot be used to read the
    other. This resamples the second sensor onto the first sensor's times, so
    that afterwards one index and one time vector describe both.

    Both time vectors must be referenced to the SAME origin. Re-zeroing each
    sensor on its own first sample destroys exactly the information this
    needs: it makes two recordings that began seconds apart both start at
    zero, and they then look simultaneous when they are not.

    Reference times outside the other sensor's recording are filled with NaN
    rather than held at the nearest sample. Holding invents a flat piece of
    signal for a time the sensor was not recording, and that invented piece
    integrates into a believable angle.

    Parameters
    ----------
    refTime : numpy array (Nx1)
        Sample times of the sensor being kept, in seconds on the common clock
    sigTime : numpy array (Mx1)
        Sample times of the signal being resampled, on that same clock
    sigDat : numpy array (Mx1) or (MxK)
        The signal to resample

    Returns
    -------
    sigOut : numpy array (Nx1) or (NxK)
        sigDat on refTime, NaN wherever sigTime does not reach
    nGap : int
        How many reference samples have no coverage, i.e. how many are NaN

    """
    sigDat = np.array(sigDat)
    oneColumn = 0

    if sigDat.ndim == 1:
        sigDat = sigDat[:,np.newaxis]
        oneColumn = 1

    nCols = sigDat.shape[1]
    sigOut = np.zeros([len(refTime), nCols])

    for jj in range(nCols):
        sigOut[:,jj] = np.interp(refTime, sigTime, sigDat[:,jj])

    # np.interp holds the end value beyond the ends of sigTime, so the
    # uncovered samples are marked here rather than left looking real
    beforeStart = refTime < sigTime[0]
    afterEnd = refTime > sigTime[-1]
    noCoverage = beforeStart | afterEnd
    sigOut[noCoverage,:] = np.nan
    nGap = int(np.sum(noCoverage))

    if oneColumn == 1:
        sigOut = sigOut[:,0]

    return([sigOut, nGap])

def bestLagSamples(sigA, sigB, maxLagSamples):
    """
    Find the shift of sigA against sigB that matches them best.

    Each candidate lag is scored only on the samples the two actually share
    at that lag. A plain correlation pads the ends with zeros instead, so a
    large lag is scored on less signal than a small one and the best match is
    dragged towards zero: on a test pair shifted by a known 3.00 s that bias
    returned 1.29 s.

    Parameters
    ----------
    sigA : numpy array (Nx1)
        First signal
    sigB : numpy array (Nx1)
        Second signal, the same length as the first
    maxLagSamples : int
        Largest shift considered, in samples, either way

    Returns
    -------
    lagSamples : int
        Samples by which sigA falls after sigB

    """
    lagList = range(-maxLagSamples, maxLagSamples+1)
    scores = np.zeros(len(lagList))

    for jj in range(len(lagList)):
        shift = lagList[jj]

        if shift >= 0:
            segA = sigA[shift:]
            segB = sigB[:len(sigB)-shift]
        else:
            segA = sigA[:len(sigA)+shift]
            segB = sigB[-shift:]

        segA = segA - np.mean(segA)
        segB = segB - np.mean(segB)
        denom = np.sqrt(np.sum(segA**2)*np.sum(segB**2))

        if denom == 0:
            scores[jj] = 0
        else:
            scores[jj] = np.sum(segA*segB)/denom

    bestIdx = int(np.argmax(scores))
    lagSamples = lagList[bestIdx]

    return(lagSamples)

def envelopeLag(rawTimeA, gyrA, rawTimeB, gyrB, smoothList = (2, 3.5, 5), maxLagSec = 10, tolSec = 0.25):
    """
    Measure how far apart two sensors' activity sits on the common clock.

    This is a CHECK and not a correction: it says whether two files really do
    describe the same instants once their absolute timestamps are used.
    Nothing is shifted by what it returns.

    The ACTIVITY ENVELOPE is correlated rather than the angular velocity
    itself. A turning signal is periodic, so it matches itself at every turn
    period and the best-matching shift can sit a whole turn away from the
    truth: on the alpine race collection the raw roll rate gave lags of 1.25
    to 1.37 s whose sign flipped from trial to trial, which is half a turn
    period and not a clock offset. The envelope of a whole recording rises
    once when the rider sets off and falls once when they stop, so it has a
    single unambiguous match.

    The envelope is built at several smoothing widths and the answer is only
    returned when they agree. A real disagreement between two clocks is a
    property of the data and does not care how hard the envelope is smoothed;
    an estimate that moves when the smoothing changes is describing the
    method rather than the sensors. On the 2026 snowboard collection, 48 of
    52 paired trials agree across these widths and every one of those 48 sits
    within 0.15 s of zero, while the 4 that disagree swing by up to 3.2 s and
    read near zero at the narrowest width. Without this gate those 4 trials
    raise a warning about sound sensors, which is how a check gets ignored.

    Parameters
    ----------
    rawTimeA : numpy array (Nx1)
        Raw timestamp column of the first sensor, in microseconds
    gyrA : numpy array (Nx3)
        That sensor's gyroscope. Pass the WHOLE recording rather than the
        trial window: the still time before and after the run is what makes
        the envelope unambiguous
    rawTimeB : numpy array (Mx1)
        Raw timestamp column of the second sensor, in microseconds
    gyrB : numpy array (Mx3)
        The second sensor's gyroscope, whole recording
    smoothList : tuple, optional
        Widths of the moving averages used to form the envelope, in seconds.
        Not modified
    maxLagSec : float, optional
        Largest lag considered, in seconds
    tolSec : float, optional
        How far the widths may disagree before the answer is withheld

    Returns
    -------
    lagSec : float
        Seconds by which A's activity falls after B's. NaN when the widths
        disagree, or when the two recordings do not overlap enough to answer

    """
    timeA = rawTimeA*(1e-6)
    timeB = rawTimeB*(1e-6)

    magA = np.sqrt(np.sum(np.array(gyrA)**2, axis = 1))
    magB = np.sqrt(np.sum(np.array(gyrB)**2, axis = 1))

    # Both are put on one evenly spaced grid covering the time they share. The
    # grid is in absolute seconds, so the two sensors' own sample rates and
    # start instants stop mattering here. It is deliberately coarse: the
    # envelope is smoothed over seconds, so there is nothing finer left in it
    gridStep = 0.05
    t0 = max(timeA[0], timeB[0])
    t1 = min(timeA[-1], timeB[-1])
    overlapSec = t1 - t0
    widestSmooth = max(smoothList)

    if overlapSec < 2*widestSmooth:
        print('   the two recordings overlap by only ' + str(round(overlapSec,1)) +
              ' s, too little to check the alignment')
        return(np.nan)

    grid = np.arange(t0, t1, gridStep)
    rawEnvA = np.interp(grid, timeA, magA)
    rawEnvB = np.interp(grid, timeB, magB)

    estimates = []

    for ii in range(len(smoothList)):
        smoothSec = smoothList[ii]
        nSmooth = int(smoothSec/gridStep)
        kernel = np.ones(nSmooth)/nSmooth
        envA = np.convolve(rawEnvA, kernel, mode = 'same')
        envB = np.convolve(rawEnvB, kernel, mode = 'same')

        # The moving average runs off the ends of the signal and averages
        # against nothing there, so those samples are dropped
        edge = int(nSmooth/2)
        envA = envA[edge:len(envA)-edge]
        envB = envB[edge:len(envB)-edge]

        maxLagSamples = int(maxLagSec/gridStep)
        quarterGrid = int(len(envA)/4)

        if maxLagSamples > quarterGrid:
            maxLagSamples = quarterGrid

        lagSamples = bestLagSamples(envA, envB, maxLagSamples)
        estimates.append(lagSamples*gridStep)

    spread = max(estimates) - min(estimates)

    if spread > tolSec:
        print('   the alignment check does not settle: ' +
              str([round(x,2) for x in estimates]) + ' s at smoothing ' +
              str(list(smoothList)) + ' s. It is saying nothing either way '
              'about this pair rather than guessing')
        return(np.nan)

    lagSec = float(np.median(estimates))

    return(lagSec)

def selectStudyFoot(FilePath):
    """
    Ask once which foot the IMU was worn on, and remember it for the study.

    A single-IMU indoor protocol puts the sensor on the same foot for every
    subject and every trial, so this is a property of the study rather than of
    a file. It is asked once, saved next to the data as StudyFoot.npy, and read
    back silently on every later run -- the same load-or-prompt pattern as
    delimitTrial in XSENSORFunctions.

    It matters because the inversion/eversion gyroscope is signed about the
    fore-aft axis and the two feet are mirror images, so a formula written for
    one foot reports eversion where the other reports inversion. Getting it
    wrong does not raise anything; it silently swaps two output columns.

    To change the answer later, delete StudyFoot.npy and re-run.

    Parameters
    ----------
    FilePath : str
        Folder holding the study's IMU files. The selection is saved here, so
        it travels with the data rather than with the script.

    Returns
    -------
    Foot : str
        'Left' or 'Right'.

    """
    savePath = FilePath + 'StudyFoot.npy'

    if os.path.exists(savePath) == True:
        Foot = str(np.load(savePath, allow_pickle=True))
        print('Study foot: %s (from StudyFoot.npy)' % Foot)
        return(Foot)

    # askDataCheck rather than messagebox.askyesno. askyesno returns False
    # when its window is destroyed as well as when No is pressed, and the
    # answer here is saved immediately and never asked again - so an
    # interrupted question used to fix the study foot as Right, silently
    # and permanently. See the askDataCheck docstring.
    isLeft = askDataCheck('Which foot was the IMU worn on for this study?'
                          '\n\nYes  =  LEFT foot'
                          '\nNo   =  RIGHT foot',
                          title='Study foot')

    # No default is safe. The foot sets the sign of the inversion/eversion
    # gyroscope, so a wrong answer does not fail loudly, it just mirrors a
    # channel for every trial in the study
    if isLeft is None:
        raise RuntimeError('The study foot was not chosen, so nothing has '
                           'been saved. Run again and answer the question: '
                           'it sets the sign of the inversion/eversion '
                           'gyroscope for every trial and must not be guessed.')

    if isLeft == True:
        Foot = 'Left'
    else:
        Foot = 'Right'

    np.save(savePath, np.array(Foot, dtype=object))
    print('Study foot: %s (saved to StudyFoot.npy)' % Foot)

    return(Foot)


def xcorr_fun(parent_sig, child_sig, tot_shift):
    """
    Windowed Pearson cross-correlation between two signals.

    Only the child signal is shifted, over a bounded range of lags. Two reasons
    this is preferred over maximising a raw correlation across every lag:

    * The value returned at each lag is a Pearson coefficient, so it reads on a
      fixed -1 to 1 scale. A raw correlation magnitude depends on signal
      amplitude and tells you nothing on its own about how good the match is,
      which makes a bad alignment hard to recognise when stepping through.
    * Bounding the search means a lag larger than physically plausible cannot be
      returned at all. Where two accelerometers in one unit are being aligned,
      the true offset is a sample or two, so a wide search only offers chances
      to pick up a spurious match.

    Parameters
    ----------
    parent_sig : array_like (N,)
        Reference signal, held fixed.
    child_sig : array_like (N,)
        Signal to be shifted.
    tot_shift : int
        Maximum shift in either direction; the search covers
        [-tot_shift, +tot_shift] samples.

    Returns
    -------
    xcorr_lag : numpy array (2*tot_shift+1,)
        Lag, in samples, for each correlation value.
    xcorr_corr : numpy array (2*tot_shift+1,)
        Pearson correlation coefficient at each lag.

    Notes
    -----
    The coefficient at every lag is assembled from one FFT cross-correlation
    (the sum of products) plus cumulative sums of the zero-padded child (its sum
    and sum of squares), rather than by rebuilding and correlating the signal at
    each lag in turn. On a 1.25M-sample file that is ~0.5 s against ~35 s for the
    loop, with results equal to within 8e-16.

    ONE CAVEAT. Variance here is computed as E[x^2] - E[x]^2, which loses
    precision when a signal carries a large DC offset relative to its variance.
    Measured against a mean-subtracting reference: ~1e-16 at zero mean, 7e-10 at
    mean 1e3 / SD 1, 2.8e-3 at mean 1e6 / SD 1. The returned LAG was correct in
    every case. Accelerometer axes are near zero mean so this does not arise in
    align_fuse_extract_IMU, but it WOULD matter for a strictly positive signal
    such as a GRF or a pressure trace -- subtract the mean of each signal before
    calling if you use this function for that.

    """
    parent_sig = np.asarray(parent_sig, dtype=float)
    child_sig = np.asarray(child_sig, dtype=float)

    # Zero-pad the shorter signal so both are equal length
    if len(parent_sig) < len(child_sig):
        parent_sig = np.concatenate((parent_sig,
                                     np.zeros(len(child_sig) - len(parent_sig))))
    elif len(parent_sig) > len(child_sig):
        child_sig = np.concatenate((child_sig,
                                    np.zeros(len(parent_sig) - len(child_sig))))

    N = len(parent_sig)
    xcorr_lag = np.arange(-tot_shift, tot_shift + 1, dtype=float)
    lags = xcorr_lag.astype(int)

    full = sig.correlate(parent_sig, child_sig, mode='full', method='fft')
    Spm = full[lags + (N - 1)]

    cs = np.concatenate(([0.0], np.cumsum(child_sig)))
    cs2 = np.concatenate(([0.0], np.cumsum(child_sig**2)))
    pos = np.clip(lags, 0, None)
    neg = np.clip(-lags, 0, None)
    # shift >= 0 keeps child[:N-shift]; shift < 0 keeps child[|shift|:]
    Sm = np.where(lags >= 0, cs[N - pos], cs[N] - cs[neg])
    Sm2 = np.where(lags >= 0, cs2[N - pos], cs2[N] - cs2[neg])

    p_mean = np.mean(parent_sig)
    p_var = np.mean(parent_sig**2) - p_mean**2
    m_mean = Sm/N
    m_var = Sm2/N - m_mean**2

    cov = Spm/N - p_mean*m_mean
    with np.errstate(invalid='ignore', divide='ignore'):
        xcorr_corr = cov/np.sqrt(p_var*m_var)

    # Guard against zero-variance signals, which would divide by zero
    bad = (np.sqrt(max(p_var, 0.0)) < 1e-12) | (np.sqrt(np.clip(m_var, 0, None)) < 1e-12)
    xcorr_corr[bad] = 0.0

    return xcorr_lag, xcorr_corr


def align_fuse_extract_IMU(LGdat, HGdat):
    """
    Function to align, fuse, and extract all IMU information

    The high-g accelerometer is interpolated to the low-g accelerometer using
    the UNIX time-stamps in the innate files. The two accelerometers are then
    aligned using a cross correlation. Typically this results in a 1 frame
    phase shift

    Parameters
    ----------
    LGdat : dataframe
        low-g data frame that is extracted as raw data from Capture.U. This
        dataframe contains both the low-g accelerometer and the gyroscope.
    HGdat : dataframe
        high-g data frame that is extracted as raw data from Capture.U.

    Returns
    -------
    LGtime : numpy array (Nx1)
        time (UNIX) from the low-g file
    acc : numpy array (Nx3)
        X,Y,Z fused (between low-g and high-g) acceleration from the IMU
    gyr : numpy array (Nx3)
        X,Y,Z gyroscope from the IMU

    """
    # LGdat: low-g dataframe (contains accelerometer and gyroscope)
    # HGdat: high-g data frame (contains only accelerometer)

    # Need to align the data
    # 1: get the data collection frequency from the low-g acclerometer
    acc_lg = np.array(LGdat.iloc[:,2:5])
    gyr = np.array(LGdat.iloc[:,5:])

    dum = np.array(HGdat.iloc[:,2:])

    HGtime = np.array(HGdat.iloc[:,0])
    LGtime = np.array(LGdat.iloc[:,0])

    idx = (LGtime < np.max(HGtime))*(LGtime >= np.min(HGtime))
    LGtime = LGtime[idx]
    acc_lg = acc_lg[idx,:]
    gyr = gyr[idx,:]

    # Create an empty array to fill with the resampled/downsampled high-g acceleration
    resamp_HG = np.zeros([len(LGtime),3])

    for jj in range(3):
        f = scipy.interpolate.interp1d(HGtime,dum[:,jj])
        resamp_HG[:,jj] = f(LGtime)

    # Cross-correlate the y-components. The search is bounded to align_shift
    # samples: the two accelerometers sit in one unit on one clock, so the true
    # offset is a sample or two, and searching every lag only offers chances to
    # land on a spurious match.
    align_shift = 1000
    [lags,corr_arr] = xcorr_fun(acc_lg[:,1],resamp_HG[:,1],align_shift)
    lag = int(lags[np.argmax(corr_arr)])

    if lag > 0:
        LGtime = LGtime[lag:]
        gyr = gyr[lag:,:]
        acc_lg = acc_lg[lag:,:]
        resamp_HG = resamp_HG[:-lag,:]

    elif lag < 0:
        LGtime = LGtime[:lag]
        gyr = gyr[:lag,:]
        acc_lg = acc_lg[:lag,:]
        resamp_HG = resamp_HG[-lag:,:]

    acc = acc_lg

    # Find when the data is above/below 16G and replace with high-g accelerometer
    for jj in range(3):
        idx = np.abs(acc[:,jj]) > (9.81*16-0.1)
        acc[idx,jj] = resamp_HG[idx,jj]

    return [LGtime,acc,gyr]

def plotContactWindow(t, accMag, HS, MS, nUsed = 21, padStrides = 1.5):
    """
    Draw the contacts feeding a windowed calculation, zoomed to that window.

    Only the first nUsed contacts of a section reach a calculation that runs
    over a fixed number of strides. On a trail recording that is twenty
    strides out of four hundred: about ten seconds at the start of a section
    that can run for ten minutes. Drawing the whole section leaves the part
    being judged a few pixels wide, and the axes scaled by impact spikes far
    outside it, so the check cannot be made.

    The view is therefore cut to the window itself with a stride or so of
    context on each side. Contacts beyond the window are still drawn where
    they fall inside the view, faintly: they are what the window ends against,
    but a ragged detection later in the section does not affect the result and
    is not a reason to reject the trial.

    Draws into the current axes, so the caller owns the figure and any
    subplot layout.

    Parameters
    ----------
    t : numpy array
        time (sec), same length as accMag
    accMag : numpy array
        acceleration magnitude, or any signal the contacts sit on
    HS : numpy array
        every contact index the detector found, in order
    MS : numpy array
        every mid-stance index
    nUsed : int
        how many contacts the calculation consumes. The default 21 is the 20
        strides the sample entropy scripts use
    padStrides : float
        context to keep either side of the window, in strides

    Returns
    -------
    countNote : str
        A short description of what was found, for the caller's title. It
        says so plainly when there are too few contacts to fill the window

    """
    usedHS = HS[:nUsed]
    spareHS = HS[nUsed:]

    if len(usedHS) > 0:
        lastUsed = usedHS[-1]
        usedMS = MS[MS <= lastUsed]
    else:
        lastUsed = 0
        usedMS = MS[:0]

    # The pad is measured in strides rather than seconds or samples, so it
    # does not need to know the collection rate or the athlete's cadence
    if len(usedHS) > 1:
        strideSamples = int(np.median(np.diff(usedHS)))
    else:
        strideSamples = int(len(t)/20)

    padSamples = int(padStrides*strideSamples)

    if len(usedHS) > 0:
        viewStart = max(usedHS[0] - padSamples, 0)
        viewEnd = min(lastUsed + padSamples, len(t)-1)
    else:
        viewStart = 0
        viewEnd = len(t)-1

    inView = (spareHS >= viewStart)*(spareHS <= viewEnd)
    shownHS = spareHS[inView]

    plt.plot(t[viewStart:viewEnd+1], accMag[viewStart:viewEnd+1],
             color = '0.8', label = 'acceleration magnitude')
    plt.plot(t[shownHS], accMag[shownHS], 'x', color = '0.6',
             label = 'contacts not used')
    plt.plot(t[usedHS], accMag[usedHS], 'bs', markersize = 4,
             label = 'contacts used')
    plt.plot(t[usedMS], accMag[usedMS], 'rx', label = 'mid-stance')

    if len(HS) >= nUsed:
        plt.axvspan(t[usedHS[0]], t[lastUsed], color = 'C2', alpha = 0.12)
        windowSec = t[lastUsed] - t[usedHS[0]]
        countNote = (str(len(HS)) + ' contacts, window ' +
                     str(round(windowSec,1)) + ' s')
    elif len(HS) == 0:
        countNote = 'NO contacts found'
    else:
        countNote = ('ONLY ' + str(len(HS)) + ' contacts, ' +
                     str(nUsed) + ' are needed')

    plt.xlim(t[viewStart], t[viewEnd])

    return(countNote)

def estIMU_FC_MS_running(acc, gyr, t, HS_thresh):
    """
    Detect foot contact and mid-stance from a foot-mounted IMU, RUNNING.

    The suffix is load-bearing, exactly as it is on estIMU_FC_MS_walking.
    These are two different detectors for two different gaits and neither has
    been validated on the other's data. This one finds contact from a jerk
    threshold the caller supplies and then takes the minimum of the fore-aft
    acceleration nearby; the walking one adds a swing confirmation, a gyro
    integral confirmation and a minimum gap, all tuned on treadmill walking.
    Do not repoint a running script at the walking detector, or the reverse,
    without validating it on that data first.

    This was called estIMU_HS_MS and lived as a local copy in each script
    that used it. Those copies had drifted: Validation_Trail/trailrun had
    HS_thresh hard-coded to 5e8 rather than taking it as an argument, and
    Performance_trailrun carries a different and more developed detector that
    is deliberately NOT folded in here - it low-pass filters the acceleration,
    refines contact on the vertical axis rather than the fore-aft one, and
    requires a downward pre-contact velocity. Folding that in would change
    every other script's detections, so it needs validating on its own.

    Parameters
    ----------
    acc : numpy array (Nx3)
        X,Y,Z acceleration from the IMU
    gyr : numpy array (Nx3)
        X,Y,Z gyroscope from the IMU
    t : numpy array (Nx1)
        time (sec)
    HS_thresh : float
        Squared-jerk threshold a candidate contact must exceed. There is no
        default on purpose: it is collection-specific, and a silent default
        is how a threshold tuned on one study ends up running on another

    Returns
    -------
    HS : numpy array
        Foot contact indices
    MS : numpy array
        Mid-stance indices

    Notes
    -----
    The search windows below are in SAMPLES, not seconds: a 200 sample
    half-window and a 500 sample refractory gap after each contact. At the
    ~1125 Hz these sensors usually run that is about 0.18 s and 0.44 s, but
    a file recorded at another rate silently changes what they mean, and
    files at double rate do occur. Measure the rate before trusting these on
    a new collection.

    """
    HS_sig = (np.gradient(np.linalg.norm(acc,axis=1),t))**2
    gyr_energy = (np.linalg.norm(gyr,axis=1))**2

    # Create a midstance detection signal. Copied rather than aliased: the
    # line below writes into this array, and without the copy it would also
    # overwrite gyr_energy, which is a trap for anyone who later reads it
    MS_sig = gyr_energy.copy()

    # Only want values above 2g as they will be excluded, may need to reduce
    # this threshold
    idx = np.linalg.norm(acc,axis = 1) > 2.5*9.81
    MS_sig[idx] = 1e6

    window = 200
    jj = 200
    HS = []

    while jj < len(HS_sig)-1000:
        if HS_sig[jj] > HS_thresh:
            # Find the maximum
            HS_idx = np.argmin(acc[jj-window:jj+window,0])
            HS.append(jj-window+HS_idx)
            jj = jj+500
        jj = jj+1

    # Compute the mid-stance indicies
    MS = np.array([(np.argmin(MS_sig[HS[jj]+10:HS[jj]+int((HS[jj+1]-HS[jj])*0.2)])+HS[jj]+10)  for jj in range(len(HS)-1)])
    HS = np.array(HS[:-1])

    return([HS, MS])

def estIMU_FC_MS_walking(acc, gyr, t,
              jerk_thresh=1e5,
              pre_swing_win=0.35,
              min_swing_depth=-3.0,
              post_gyro_int_win=0.40,
              post_gyro_int_thresh=50.0,
              az_peak_win=0.15,
              min_gap=1.05):
    """
    Detect foot contact (FC) events from a heel-mounted IMU, WALKING ONLY.

    The _walking suffix is load-bearing. min_gap defaults to a walking stride
    and every threshold below was tuned on treadmill walking at 0.6-1.6 m/s
    across -15 to +15 deg. It has NOT been validated for running, trail
    running, tennis, ski or snowboard, and the scripts for those keep their
    own detectors deliberately. Do not repoint them at this one without
    validating first.

    Originally tuned on treadmill walking across slopes (−15° to +15°) and
    speeds 0.6-1.6 m/s. Validated in the field against XSENSOR insoles on the
    Scarpa trek trail (Sept 2026): it resolves >94%% of steps uphill and
    downhill, and stride time is unbiased to within a few ms. See the Notes on
    what the detected event means on steep uphill terrain.

    Detection pipeline (4 steps)
    -----------------------------
    1. **Jerk peak** — squared jerk of the filtered ||acc|| norm
       (np.gradient(||acc||, t))² exceeds *jerk_thresh*. All three
       accelerometer axes contribute, making the detector robust to changes in
       the dominant impact axis with slope and contact style.

    2. **Swing confirmation** — the fore-aft acceleration (az) must dip
       below *min_swing_depth* within *pre_swing_win*
       seconds before the candidate. This confirms the foot was in forward
       swing immediately before contact.

    3. **Gyro integral confirmation** — the integral of gyroscope norm
       (total angular displacement, degrees) over *post_gyro_int_win* seconds
       after the candidate must be below *post_gyro_int_thresh*. A foot
       settling into stance quickly becomes rotationally quiet, integrating
       to a small total angle; a spurious mid-swing event keeps the foot
       rotating, accumulating far more angular displacement over the same
       window. This is more robust than a mean check because it captures
       the *duration* of post-event rotation, not just its instantaneous
       magnitude.

    4. **az local maximum re-anchor** — the candidate index is refined to the
       peak of az_corr within ±*az_peak_win* seconds. This centres every
       detection on the peak fore-aft deceleration at initial contact,
       giving a consistent biomechanical landmark regardless of slope or speed.

    Parameters
    ----------
    acc : numpy array (N, 3)
        Filtered X/Y/Z acceleration (m/s²). Apply a 2nd-order 50 Hz
        Butterworth low-pass filter before passing in (see :func:`filtIMUsig`).
    gyr : numpy array (N, 3)
        Filtered X/Y/Z gyroscope (deg/s).
    t : numpy array (N,)
        Time vector (seconds).
    jerk_thresh : float, optional
        Minimum squared jerk of ||acc|| norm to consider as a candidate event.
        Default 1e5. **Tuning knob** — increase to reduce false positives on
        noisy trials; decrease if contacts are being missed.
    pre_swing_win : float, optional
        Duration (s) of the window before the candidate searched for a
        negative az trough. Default 0.35 s.
    min_swing_depth : float, optional
        az_corr must dip below this value (m/s²) in pre_swing_win to pass
        swing confirmation. Default −3.0 m/s² (optimised across slopes
        −15° to +15° and speeds 0.6–1.6 m/s; original value was −1.0 m/s²).
        **Tuning knob** — make less negative to relax the check.
    post_gyro_int_win : float, optional
        Duration (s) of the post-contact window over which the gyroscope norm
        is integrated to verify stance. Default 0.40 s. A longer window better
        discriminates spurious mid-swing events (foot keeps rotating) from true
        contacts (foot quickly settles). **Tuning knob** — reduce only if the
        window overlaps the next stride at very fast cadences.
    post_gyro_int_thresh : float, optional
        Maximum integrated gyro norm (degrees = total angular displacement)
        in post_gyro_int_win to confirm stance. **Default 50 deg. This
        number depends on the protocol - set it per study, do not assume
        the default suits yours. Two collections have been measured against
        insoles and they disagree.**

        The original 50 deg came from manual labelling on a TREADMILL across
        slopes −15° to +15° and speeds 0.6–1.6 m/s, where good contacts
        accumulated < 35° and spurious ones > 43° — a clean separation. That
        separation does not survive a real trail descent: a foot still
        rotating when the window opens integrates past 50°, and a genuine
        contact is discarded.

        TrekInField, 2026, trekking boots on sustained trail descents:
        90° beat 50° on 7 subjects × 2 feet against XSENSOR insoles,
        improving downhill wide recall on 13 of 14 feet (mean +2.5 pp) with
        precision flat (+0.06 pp) and uphill flat (+0.14 pp). All four of
        the originally validated subjects improved, so on that protocol 50°
        was discarding real contacts for everybody. See the TrekInField
        ProjectReferenceDocument §6.5.

        WorkwearInternalPanelsI, 2025, work boots on the trail course:
        90° was clearly WORSE. Over 27 trials and 9 subjects against the
        insoles, recall fell 7.5 pp (72.8 to 65.3) and precision fell
        11.7 pp (76.2 to 64.5); recall dropped on 19 of 27 trials and
        precision on all 9 subjects. The damage was largest on the trials
        where 50° was already working best - of the 9 trials with 50°
        precision at or above 85%, raising the gate cost 10.4 pp of recall
        and 12.6 pp of precision - so it is not an artefact of trials the
        detector was failing anyway.

        Read the two together: the gate decides how much the foot may still
        be rotating and still count as landed, so it tracks how much real
        rotation the terrain produces. A sustained descent needs the wider
        gate; a flatter mixed course does not, and there the width only
        admits noise. Set it from evidence for the collection in hand.

        Do not raise it above about 120° under any protocol. Uphill
        precision degrades there, and by 160° downhill collapses.

        Note the gate is not purely additive, because min_gap imposes a
        refractory period: admitting an earlier candidate can suppress the
        one after it. On the 2025 Danner walking collection, raising 50 to
        90 admitted 94 new contacts and dropped 51 old ones, for a net 43.

        **Tuning knob** — increase if contacts are missed at higher speeds.
    az_peak_win : float, optional
        Half-width (s) of the window around the confirmed candidate within
        which the az_corr local maximum is searched for re-anchoring.
        Default 0.15 s.
    min_gap : float, optional
        Minimum time (s) between successive detections; enforces a physiological
        lower bound on stride time. Default 1.05 s (optimised; original 0.75 s).
        **Tuning knob** — reduce only if studying conditions with stride times
        shorter than ~1.05 s (e.g. running or fast level walking).

    Returns
    -------
    FC : numpy array of int
        Sample indices of detected foot contact events.
    MS : numpy array of int
        Mid-stance sample indices, one per stride between successive FC.

    Notes
    -----
    * On steep uphill ground the detected event is the moment the foot comes to
      rest, which precedes the arrival of load by ~130-240 ms (measured against
      insoles, Sept 2026). The foot is genuinely stationary through that gap
      (gyro 32-45 deg/s, at or below mid-stance), so the event is the right
      landmark for a zero-velocity update, but it is NOT the instant of
      loading. Anything defined by load -- contact time, impulse, COM work
      phasing -- will read long uphill if taken from these events. Downhill the
      two coincide to within ~30 ms.
    * The function supersedes the original ``estIMU_HS_MS`` velocity-integral
      swing confirmation, which was unreliable on inclined surfaces.

    Examples
    --------
    >>> FC, MS = estIMU_FC_MS_walking(acc, gyr, t)
    """
    freq     = 1.0 / np.mean(np.diff(t))
    acc = filtIMUsig(acc, 50, t)
    gyr = filtIMUsig(gyr, 50, t)
    acc_norm = np.linalg.norm(acc, axis=1)
    gyr_norm = np.linalg.norm(gyr, axis=1)

    # Step 1 signal: squared jerk of acc norm (all axes)
    jerk_sig = (np.gradient(acc_norm, t)) ** 2

    # Fore-aft channel for steps 2 and 4, straight from the sensor. The belt
    # offset this used to remove does not exist overground.
    az_corr = acc[:, 2]

    pre_samp  = int(pre_swing_win     * freq)
    int_samp  = int(post_gyro_int_win * freq)
    peak_samp = int(az_peak_win       * freq)
    gap_samp  = int(min_gap           * freq)
    start     = int(0.5 * freq)
    end       = len(jerk_sig) - int_samp - 10

    FC = []
    jj = start

    while jj < end:
        if jerk_sig[jj] > jerk_thresh:

            # Step 1: refine to local jerk peak in short forward window
            wh  = min(end, jj + int(0.3 * freq))
            idx = int(np.argmax(jerk_sig[jj:wh])) + jj

            # Step 2: swing confirmation — negative az trough before candidate
            sw_lo    = max(0, idx - pre_samp)
            swing_ok = np.min(az_corr[sw_lo:idx]) < min_swing_depth

            # Step 3: gyro integral confirmation — total angular displacement
            # after candidate must be small (foot settled into stance)
            int_end   = min(len(gyr_norm), idx + int_samp)
            gyro_int  = np.trapezoid(gyr_norm[idx:int_end], t[idx:int_end])
            stance_ok = gyro_int < post_gyro_int_thresh

            if swing_ok and stance_ok:
                # Step 4: re-anchor to local az maximum (peak fore-aft decel)
                pk_lo  = max(0,                idx - peak_samp)
                pk_hi  = min(len(az_corr) - 1, idx + peak_samp)
                fc_idx = int(np.argmax(az_corr[pk_lo:pk_hi])) + pk_lo
                FC.append(fc_idx)
                jj = fc_idx + gap_samp
            else:
                jj = idx + 1

        jj += 1
    
    # Midstance detection
    gyr_energy = (np.linalg.norm(gyr, axis=1)) ** 2

    idx    = np.linalg.norm(acc, axis=1) > 2.5 * 9.81
    MS_sig = gyr_energy.copy()
    MS_sig[idx] = 1e6
    
    MS = np.array([
        (np.argmin(MS_sig[FC[jj] + 10:
                          FC[jj] + int((FC[jj + 1] - FC[jj]) * 0.2)])
         + FC[jj] + 10)
        for jj in range(len(FC) - 1)
    ])
    FC = np.array(FC[:-1])

    return (FC, MS)

def findRotToLab(accel_vec):
    """
    Function to find the rotation of the foot flat acceleration vector to the
    defined lab gravity coordinate system.

    Parameters
    ----------
    accel_vec : numpy array
        3x1 vector of the x,y,z acceleration at foot flat

    Returns
    -------
    theta : numpy array
        3x1 vector for the rotation from the foot flat acceleration to the lab
        coordinate system (deg)

    """
    iGvec = accel_vec
    iGvec = iGvec/np.linalg.norm(iGvec)
    # Define the lab coordinate system gravity vector
    lab_Gvec = np.array([1,0,0]).T
    #______________________________________________________________________
    # Compute the rotation matrix
    C = np.cross(lab_Gvec,iGvec)
    D = np.dot(lab_Gvec,iGvec)
    Z = np.array([[0,-C[2],C[1]],[C[2],0,-C[0]],[-C[1],C[0],0]])
    # Note: test the rotation matrix (R) that the norm of the colums and the rows is 1
    R = np.eye(3)+Z+(Z@Z)*(1-D)/np.linalg.norm(C)**2
    # Compute the rotation angles
    theta = np.zeros(3) # Preallocate
    theta[1] = arctan2(-R[2,0],np.sqrt(R[0,0]**2+R[1,0]**2))
    # Conditional statement in case theta[1] is +/- 90 deg (pi/2 rad)
    if theta[1] == np.pi/2:
        theta[2] = 0
        theta[0] = arctan2(R[0,1],R[1,1])
    elif theta[1] == -np.pi/2:
        theta[2] = 0
        theta[0] = -arctan2(R[0,1],R[1,1])
    else:
        theta[2] = arctan2(R[1,0]/cos(theta[1]),R[0,0]/cos(theta[1]))
        theta[0] = arctan2(R[2,1]/cos(theta[1]),R[2,2]/cos(theta[1]))
    theta = theta*180/np.pi
    return theta

def intp_strides(var, landings, GS):
    """
    Function to interpolate the variable of interest across a stride
    (from foot contact to subsequent foot contact) in order to plot the
    variable of interest over top each other

    Parameters
    ----------
    var : list or numpy array
        Variable of interest. Can be taken from a dataframe or from a numpy array
    landings : list
        Foot contact indices
    GS : list or numpy array
        Indices of good strides to interpolate

    Returns
    -------
    intp_var : numpy array
        Interpolated variable to 101 points with the number of columns dictated
        by the number of strides.

    """
    # Preallocate
    intp_var = np.zeros((101,len(GS)-1))
    # Index through the strides
    for ii in range(len(GS)-1):
        dum = var[landings[GS[ii]]:landings[GS[ii]+1]]
        f = scipy.interpolate.interp1d(np.arange(0,len(dum)),dum)
        intp_var[:,ii] = f(np.linspace(0,len(dum)-1,101))

    return intp_var

def computeRunSpeedIMU(acc, gyr, HS, MS, GS, t):
    """
    Estimate running speed from IMU signals.

    This function rotates the acceleration signal into an inertial coordinate
    system based on the integrand of the gyroscope signal. This rotation is
    performed in order to account for the gravitational acceleration. The
    corrected inertial coordinate system acceleration is then double
    integrated to estimate the displacement. The integrations are linearly
    corrected. Note that all time continuous signals span from foot contact
    to the subsequent midstance. The final displacement calculation is from
    foot contact to the subsequent foot contact.

    Parameters
    ----------
    acc : numpy array (Nx3)
        X,Y,Z acceleration from the IMU
    gyr : numpy array (Nx3)
        X,Y,Z gyroscope from the IMU
    HS : list
        Heel-strike (foot contact events) indices
    MS : list
        Mid-stance indices
    GS : list
        Indices that indicate good strides
    t : numpy array (Nx1)
        time (seconds)

    Returns
    -------
    run_speed : list
        Step-by-step running speed

    """
    # Set up a 2nd order 50 Hz low pass buttworth filter
    freq = 1/np.mean(np.diff(t))
    w = 50 / (freq / 2) # Normalize the frequency
    b, a = sig.butter(2, w, 'low')

    # Filter the IMU signals
    acc_filt = np.array([sig.filtfilt(b, a, acc[:,jj]) for jj in range(3)]).T
    gyr_filt = np.array([sig.filtfilt(b, a, gyr[:,jj]) for jj in range(3)]).T

    # Indicate the number of frames to examine the gravity during midstance
    MS_frames = 20

    run_speed = []

    for count, jj in enumerate(GS):
        # Obtain the acceleration and gyroscope from foot contact (HS) to the
        # subsequent midstance (MS). MS is needed for linear drift correction
        acc_stride_plus = acc_filt[HS[jj]:MS[jj+1],:]
        gyr_stride_plus = gyr_filt[HS[jj]:MS[jj+1],:]
        time_stride_plus = t[HS[jj]:MS[jj+1]]
        time_stride = t[HS[jj]:HS[jj+1]]

        # Need the midstance and next foot contact indices
        MS_idx = MS[jj]-HS[jj]
        HS_idx = HS[jj+1]-HS[jj]

        # Compute the unit vector pointing in the approximate direction of gravity
        Fflat_accel = np.mean(acc_stride_plus[MS_idx:MS_idx+MS_frames,:],axis = 0)/np.mean(np.linalg.norm(acc_stride_plus[MS_idx:MS_idx+MS_frames,:],axis = 1)).T

        # Rotation to the gravity vector: provides initial condition for gyro integration
        thetai = findRotToLab(Fflat_accel)

        # Integrate and linearly correct the gyroscope
        theta = cumtrapz(gyr_stride_plus,time_stride_plus,initial=0,axis=0)
        theta = theta-theta[MS_idx,:] # Midstance should be zero
        # Linear correction
        slope = theta[-1,:]/(len(theta)-MS_idx-1)
        drift = (slope*np.ones([len(theta),3]))*(np.array([range(len(theta)),range(len(theta)),range(len(theta))])).T
        drift = drift-drift[MS_idx,:]
        theta = theta - drift
        # Gyro integration initial condition
        if count == 0:
           theta = theta-thetai
           thetai_up = thetai
        else:
           theta = theta-(thetai+thetai_up)/2 # average between the previous step
           thetai_up = thetai

        # Convert to radians
        theta = theta*np.pi/180
        # Rotate the accelerometer into the lab coordinate system (LCS)

        # Note: the rotation is built for every sample at once. It was previously a
        # list comprehension that assembled three 3x3 matrices per sample, which cost
        # ~19 s on an 18-min field file against ~1.4 s here. Same maths, same result
        # (verified bit-identical over 1639 strides on two trek trials, Sept 2026).
        cx, sx = cos(theta[:,0]), sin(theta[:,0])
        cy, sy = cos(theta[:,1]), sin(theta[:,1])
        cz, sz = cos(theta[:,2]), sin(theta[:,2])
        zz, oo = np.zeros_like(cx), np.ones_like(cx)
        Rz = np.stack([np.stack([cz,-sz,zz],-1),np.stack([sz,cz,zz],-1),np.stack([zz,zz,oo],-1)],1)
        Rx = np.stack([np.stack([oo,zz,zz],-1),np.stack([zz,cx,-sx],-1),np.stack([zz,sx,cx],-1)],1)
        Ry = np.stack([np.stack([cy,zz,sy],-1),np.stack([zz,oo,zz],-1),np.stack([-sy,zz,cy],-1)],1)
        acc_stride_plus_LCS = np.einsum('nij,nj->ni',Rz@Rx@Ry,acc_stride_plus)-np.array([9.81,0,0])

        # Integrate to get IMU velocity in the LCS
        IMU_vel = cumtrapz(acc_stride_plus_LCS,time_stride_plus,initial=0,axis=0)
        # Initial condition: IMU velocity is zero at midstance
        IMU_vel = IMU_vel-IMU_vel[MS_idx,:]
        # Remove drift
        slope = IMU_vel[-1,:]/(len(IMU_vel)-MS_idx-1)
        drift = (slope*np.ones([len(IMU_vel),3]))*(np.array([range(len(IMU_vel)),range(len(theta)),range(len(IMU_vel))])).T
        drift = drift-drift[MS_idx,:]
        IMU_vel = IMU_vel-drift
        # Integrate to get step length in the LCS
        IMU_SL = np.trapezoid(IMU_vel[0:HS_idx,:],time_stride,axis=0)
        run_speed.append(np.linalg.norm(IMU_SL)/(time_stride[-1]-time_stride[0]))

    return run_speed


#______________________________________________________________________________
# Processing-decision helpers.
# Note: these three functions are kept byte-identical to the copies in the
# other BOA-PFL repos:
#     XSENSOR/XSENSORFunctions.py
#     TreadmillCodeBOA/Python/TreadmillFunctions.py
#     OvergroundLabCode/Python/OvergroundFunctions.py
# There is no shared package across these repos, so if you change one,
# change the others in the same commit. Verified identical 2026-12-09:
# loadProcessingDecisions 2544 chars, saveProcessingDecision 1831,
# askDataCheck 2581.


def loadProcessingDecisions(fPath, scriptName):
    """
    Load the data-quality decisions recorded by previous runs of this script.

    Decisions live in 0_ProcessingDecisions_<scriptName>.csv beside the data.
    The name carries the script because one data folder is often read by
    several scripts, and they do not judge the same thing - a trial that is
    unusable for one analysis can be perfectly good for another. A shared file
    would let one script's rejection silently govern the rest.

    The file is append-only: correcting a decision means adding a later row for
    the same file rather than editing the original, so the record of what was
    judged and when is preserved. The most recent row for a file is the one
    that counts.

    Reading these back is what stops a trial being judged a second time. A file
    already marked good is processed without the dialog box appearing again.

    Rejected files are left where they are. Nothing is moved out of the folder,
    so a rejected trial can still be opened and looked at; it is this record,
    not the folder, that decides what gets processed.

    Parameters
    ----------
    fPath : str
        Path to the folder holding the data and the decision file
    scriptName : str
        Short name of the calling script, set as a constant at the top of it

    Returns
    -------
    decisions : dict
        File name -> 'good' or 'bad'. Empty if nothing has been decided yet.

    """
    decisionFile = fPath + '0_ProcessingDecisions_' + scriptName + '.csv'
    if os.path.exists(decisionFile) == False:
        return {}

    dat = pd.read_csv(decisionFile)

    # The latest row for a file wins. Sort on the parsed timestamp, not on the
    # raw text: opening this file in Excel to correct a decision rewrites every
    # timestamp into the local format, and sorting those as text puts 9:52
    # after 10:15 because the hour has no leading zero. A row whose timestamp
    # will not parse at all is taken as the newest, since that is almost always
    # someone having typed a correction in by hand.
    stamps = pd.to_datetime(dat['Timestamp'], errors='coerce', format='mixed')
    dat['SortStamp'] = stamps
    dat_sorted = dat.sort_values('SortStamp', kind='stable', na_position='last')
    latest = dat_sorted.drop_duplicates(subset='FileName', keep='last')

    # Preallocate
    decisions = {}
    for ii in range(len(latest)):
        fName = latest['FileName'].iloc[ii]
        decisions[fName] = latest['Decision'].iloc[ii]

    return decisions

def saveProcessingDecision(fPath, scriptName, fName, decision, Subject='', Config='', reason=''):
    """
    Append one data-quality decision to this script's decision file.

    Call this inside the processing loop, immediately after the decision is
    made, so that a run which fails part way through still keeps every decision
    taken up to that point.

    Note: this appends on purpose, and is the one place in these scripts where
    appending is correct. The file is a decision history that must never be
    overwritten. Data outputs are a different matter - those are written fresh
    each run, because appending to them produces duplicate rows.

    Parameters
    ----------
    fPath : str
        Path to the folder holding the data
    scriptName : str
        Short name of the calling script, matching loadProcessingDecisions
    fName : str
        Name of the file the decision applies to. For IMU trials this is the
        low-g file, since that is what the processing loops index through.
    decision : str
        'good' or 'bad'
    Subject : str
        Subject name, for reading the file by eye
    Config : str
        Configuration, for reading the file by eye
    reason : str
        Free text. Worth filling in when a trial is rejected.

    Returns
    -------
    None

    """
    decisionFile = fPath + '0_ProcessingDecisions_' + scriptName + '.csv'
    stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    row = pd.DataFrame({'Timestamp':[stamp], 'FileName':[fName],
                        'Subject':[Subject], 'Config':[Config],
                        'Decision':[decision], 'Reason':[reason]})

    # Only write the header when the file is being created
    writeHeader = os.path.exists(decisionFile) == False
    row.to_csv(decisionFile, mode='a', header=writeHeader, index=False)


def askDataCheck(question='Is data clean?', title='Data check'):
    """
    Ask whether a trial's data is clean, telling a real answer apart from an
    interrupted one.

    messagebox.askyesno cannot do this. It returns False both when the
    reviewer presses No and when the dialog is destroyed without being
    answered - restarting the kernel part way through a data check, for
    instance - so an interruption was recorded as a rejection and the trial
    stayed excluded on every later run. askyesnocancel is no help: it returns
    False on destroy as well, not None (measured 2026-12-09).

    So the dialog is built here rather than taken from messagebox. The result
    is set only inside a button callback, which means anything else that ends
    the dialog - the window's X, a kernel restart, the process dying - leaves
    it unset, and the caller is told that nothing was decided.

    Parameters
    ----------
    question : str
        The question to put to the reviewer.
        Ex: 'Is data clean?'
    title : str
        Title for the dialog window.
        Ex: 'Data check'

    Returns
    -------
    answer : bool or None
        True if the reviewer accepted the trial, False if they rejected it,
        None if the question was never answered. NEVER record a decision when
        it is None. Tests of the form `answer == True` and `answer == False`
        are both False for None, so an unanswered trial falls through to the
        next run untouched.

    """
    # Imported here rather than at the top of the module: these function
    # files are imported by scripts that may run without a display, and a
    # missing tk should not stop them loading.
    import tkinter as tk

    # The answer lives in a container rather than a plain name so the button
    # callbacks can set it. Its ABSENCE is the signal that nothing was
    # decided, which is why nothing pre-seeds it with a default
    holder = {}

    root = tk.Tk()
    root.title(title)
    root.resizable(False, False)
    root.attributes('-topmost', True)

    def pressedYes():
        """Yes: the reviewer accepts the trial."""
        holder['answer'] = True
        root.quit()

    def pressedNo():
        """No: the reviewer rejects the trial."""
        holder['answer'] = False
        root.quit()

    # Closing the window is deliberately NOT an answer. This handler leaves
    # holder alone, so the caller gets None and records nothing
    root.protocol('WM_DELETE_WINDOW', root.quit)

    prompt = tk.Label(root, text=question, padx=30, pady=20)
    prompt.pack()

    buttonRow = tk.Frame(root)
    buttonRow.pack(pady=(0, 15))

    yesButton = tk.Button(buttonRow, text='Yes', width=10, command=pressedYes)
    yesButton.pack(side='left', padx=10)

    noButton = tk.Button(buttonRow, text='No', width=10, command=pressedNo)
    noButton.pack(side='left', padx=10)

    root.lift()
    root.mainloop()

    # mainloop has returned, either from a button or because the window went
    # away. quit only leaves the loop, so the window is destroyed here. It may
    # already be gone, which is not an error worth stopping the run for
    try:
        root.destroy()
    except Exception:
        pass

    answer = holder.get('answer', None)

    if answer is None:
        print('Data check was not answered - no decision recorded')

    return answer
