;+
; NAME:
;   fire_golden_dump
;
; PURPOSE:
;   Save in-memory FIREHOSE intermediates to FITS so the Python port
;   (FIREHOSE_PYRO) can be regression-tested stage by stage.
;
;   Does nothing unless the environment variable FIRE_GOLDEN_DIR is set,
;   so the instrumented pipeline behaves exactly like the original when
;   it is unset.  Never stops the pipeline: any write error is printed
;   and ignored.
;
; CALLING SEQUENCE:
;   fire_golden_dump, tag, frame, v1, [v2, v3, v4], NAMES=names, HDR=hdr
;
; INPUTS:
;   tag    - stage name, e.g. 'proc_sci', 'skymodel'
;   frame  - raw file name of the exposure being reduced (may be undefined)
;   v1..v4 - variables to save (arrays or structures; pointers/objects skipped)
;
; KEYWORDS:
;   NAMES  - string array giving the EXTNAME for each of v1..v4
;   HDR    - FITS header (string array) of the exposure, saved as table RAWHDR
;
; OUTPUT:
;   $FIRE_GOLDEN_DIR/<frame>/<tag>.fits   (<tag>_1.fits, ... on repeats)
;   Extension GOLDINFO holds provenance; one extension per variable.
;   NOTE: arrays are written by mwrfits in IDL order; numpy reads them
;   with axes reversed (IDL [x,y] -> numpy [y,x]), as usual.
;-
pro fire_golden_write1, outfile, v, name
  if n_elements(v) EQ 0 then return
  t = size(v, /type)
  if t EQ 10 OR t EQ 11 then begin
     print, 'FIRE_GOLDEN_DUMP: skipping pointer/object variable ' + name
     return
  endif
  exthdr = ['END' + string(replicate(32b, 77))]
  sxaddpar, exthdr, 'EXTNAME', strupcase(name)
  if t EQ 7 then begin
     ;; strings: write as a one-column table
     s = replicate({value: ''}, n_elements(v))
     s.value = v
     mwrfits, s, outfile, exthdr, /silent
  endif else begin
     mwrfits, v, outfile, exthdr, /silent
  endelse
end

pro fire_golden_dump, tag, frame, v1, v2, v3, v4, NAMES=names, HDR=hdr

  gdir = getenv('FIRE_GOLDEN_DIR')
  if strlen(strtrim(gdir, 2)) EQ 0 then return

  catch, err
  if err NE 0 then begin
     catch, /cancel
     print, 'FIRE_GOLDEN_DUMP: WARNING, could not write ' + tag + ': ' + !error_state.msg
     return
  endif

  if n_elements(frame) EQ 0 then fr = 'noframe' $
  else fr = file_basename(strtrim(frame[0], 2))
  fr = file_basename(fr, '.gz')
  fr = file_basename(fr, '.fits')

  outdir = gdir + path_sep() + fr
  file_mkdir, outdir
  base = outdir + path_sep() + tag
  outfile = base + '.fits'
  k = 1
  while file_test(outfile) do begin
     outfile = base + '_' + strtrim(k, 2) + '.fits'
     k = k + 1
  endwhile

  nvar = n_params() - 2
  if n_elements(names) LT nvar then begin
     names = strarr(nvar)
     for i = 0, nvar - 1 do names[i] = 'VAR' + strtrim(i + 1, 2)
  endif

  info = {tag: tag, frame: fr, date: systime(), idl_version: !version.release, $
          fire_dir: getenv('FIRE_DIR'), names: strjoin(names[0:(nvar-1) > 0], ',')}
  infohdr = ['END' + string(replicate(32b, 77))]
  sxaddpar, infohdr, 'EXTNAME', 'GOLDINFO'
  mwrfits, info, outfile, infohdr, /create, /silent

  if n_elements(hdr) GT 0 then fire_golden_write1, outfile, hdr, 'RAWHDR'

  if nvar GE 1 then fire_golden_write1, outfile, v1, names[0]
  if nvar GE 2 then fire_golden_write1, outfile, v2, names[1]
  if nvar GE 3 then fire_golden_write1, outfile, v3, names[2]
  if nvar GE 4 then fire_golden_write1, outfile, v4, names[3]

  catch, /cancel
end
