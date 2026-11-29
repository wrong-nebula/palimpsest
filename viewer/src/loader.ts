import type {
  AerialBitmapMap,
  AerialLayerKey,
  CandidateRecord,
  CandidatesJson,
  FieldSupport,
  LoadedCandidateData,
  PlmpHeader,
  PlmpPack,
} from './types';

const DATA_BASE = './data';
const PLMP_HEADER_BYTES = 64;
const EXPECTED_LAYERS = 10;

function resolveDataUrl(relativePath: string): string {
  const cleaned = relativePath.replace(/^\.?\//, '');
  return `${DATA_BASE}/${cleaned}`;
}

export async function fetchCandidatesJson(): Promise<CandidatesJson> {
  const url = `${DATA_BASE}/candidates.json`;
  const resp = await fetch(url, { cache: 'no-store' });
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url}: HTTP ${resp.status} ${resp.statusText}`);
  }
  const json = (await resp.json()) as CandidatesJson;
  if (!json || !Array.isArray(json.candidates)) {
    throw new Error('Invalid candidates.json schema: missing candidates array');
  }
  if (json.funnel.after_raw_ground_confirmation !== undefined) {
    const sidecar = await fetch(resolveDataUrl('field_support.json'), {cache: 'no-store'});
    if (!sidecar.ok) throw new Error('Ground-support catalog is missing');
    json.fieldSupport = await sidecar.json() as FieldSupport;
    for (const c of json.candidates) {
      const item = json.fieldSupport.candidates[c.candidate_id];
      if (!item || item.x_6676 !== c.x_6676 || item.y_6676 !== c.y_6676) {
        throw new Error('Ground-support catalog is out of date');
      }
    }
  }
  return json;
}

export function parsePlmpBinary(buffer: ArrayBuffer): PlmpPack {
  if (buffer.byteLength < PLMP_HEADER_BYTES) {
    throw new Error(`PLMP pack too small: ${buffer.byteLength} bytes`);
  }

  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== 'PLMP') {
    throw new Error(`Invalid PLMP magic: "${magic}"`);
  }

  const dv = new DataView(buffer);
  const version = dv.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported PLMP version: ${version}`);
  }

  const nx = dv.getUint32(8, true);
  const ny = dv.getUint32(12, true);
  const x0 = dv.getFloat64(16, true);
  const y0 = dv.getFloat64(24, true);
  const dx = dv.getFloat32(32, true);
  const n_layers = dv.getUint32(36, true);
  const n_canopy_pts = dv.getUint32(40, true);
  const z_min = dv.getFloat32(44, true);
  const z_max = dv.getFloat32(48, true);

  if (n_layers !== EXPECTED_LAYERS) {
    throw new Error(`Expected ${EXPECTED_LAYERS} planar layers, got ${n_layers}`);
  }

  const cellCount = nx * ny;
  const gridBytes = n_layers * cellCount * 4;
  const canopyBytes = n_canopy_pts * 4 * 4;
  const expectedTotal = PLMP_HEADER_BYTES + gridBytes + canopyBytes;

  if (buffer.byteLength < expectedTotal) {
    throw new Error(
      `Truncated PLMP pack: got ${buffer.byteLength} bytes, expected >= ${expectedTotal}`
    );
  }

  const header: PlmpHeader = {
    magic,
    version,
    nx,
    ny,
    x0,
    y0,
    dx,
    n_layers,
    n_canopy_pts,
    z_min,
    z_max,
  };

  // Zero-copy Float32 views on little-endian systems (64 and cellCount*4 are 4-byte aligned)
  const rawGridBuffer = new Float32Array(buffer, PLMP_HEADER_BYTES, n_layers * cellCount);
  const sliceLayer = (idx: number): Float32Array =>
    rawGridBuffer.subarray(idx * cellCount, (idx + 1) * cellCount);

  const canopyOffset = PLMP_HEADER_BYTES + gridBytes;
  const canopyPts = new Float32Array(buffer, canopyOffset, n_canopy_pts * 4);

  let maxHag = 1.0;
  for (let i = 3; i < canopyPts.length; i += 4) {
    const h = canopyPts[i];
    if (Number.isFinite(h) && h > maxHag) {
      maxHag = h;
    }
  }

  return {
    header,
    rawGridBuffer,
    layers: {
      z_gnd: sliceLayer(0),
      chm: sliceLayer(1),
      rho_gnd: sliceLayer(2),
      rrim_r: sliceLayer(3),
      rrim_g: sliceLayer(4),
      rrim_b: sliceLayer(5),
      svf: sliceLayer(6),
      lrm: sliceLayer(7),
      openness_diff: sliceLayer(8),
      flow_violation: sliceLayer(9),
    },
    canopyPts,
    maxHag,
  };
}

export async function fetchPlmpPack(packPath: string): Promise<PlmpPack> {
  const url = resolveDataUrl(packPath);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch pack ${url}: HTTP ${resp.status}`);
  }
  const buffer = await resp.arrayBuffer();
  return parsePlmpBinary(buffer);
}

async function fetchImageBitmapSafe(relativePath: string | null): Promise<ImageBitmap | null> {
  if (!relativePath) {
    return null;
  }
  const url = resolveDataUrl(relativePath);
  try {
    const resp = await fetch(url);
    if (!resp.ok) {
      return null;
    }
    const blob = await resp.blob();
    return await createImageBitmap(blob);
  } catch {
    return null;
  }
}

function deg2tileFloat(lat: number, lon: number, z: number): { fx: number; fy: number } {
  const n = Math.pow(2, z);
  const rad = (lat * Math.PI) / 180;
  const fx = ((lon + 180) / 360) * n;
  const fy = ((1 - Math.asinh(Math.tan(rad)) / Math.PI) / 2) * n;
  return { fx, fy };
}

async function stitchLiveMercatorMosaic(
  candidate: CandidateRecord,
  header: PlmpHeader,
  z: number,
  tileUrlFn: (z: number, x: number, y: number) => string
): Promise<ImageBitmap | null> {
  try {
    // Exact metric offset between pack center and candidate coordinate
    const packCenterX = header.x0 + 0.5 * header.nx * header.dx;
    const packCenterY = header.y0 + 0.5 * header.ny * header.dx;
    const shiftX = packCenterX - candidate.x_6676;
    const shiftY = packCenterY - candidate.y_6676;
    const halfWm = 0.5 * header.nx * header.dx;
    const halfHm = 0.5 * header.ny * header.dx;

    const metersPerDegLat = 110940.0;
    const metersPerDegLon = 111319.5 * Math.cos((candidate.lat * Math.PI) / 180);

    const northLat = candidate.lat + (shiftY + halfHm) / metersPerDegLat;
    const southLat = candidate.lat + (shiftY - halfHm) / metersPerDegLat;
    const westLon = candidate.lon + (shiftX - halfWm) / metersPerDegLon;
    const eastLon = candidate.lon + (shiftX + halfWm) / metersPerDegLon;

    const nw = deg2tileFloat(northLat, westLon, z);
    const se = deg2tileFloat(southLat, eastLon, z);
    const tx0 = Math.floor(nw.fx);
    const ty0 = Math.floor(nw.fy);
    const tx1 = Math.floor(se.fx);
    const ty1 = Math.floor(se.fy);

    const tileW = tx1 - tx0 + 1;
    const tileH = ty1 - ty0 + 1;
    if (tileW <= 0 || tileH <= 0 || tileW > 6 || tileH > 6) return null;

    const mosaic = document.createElement('canvas');
    mosaic.width = tileW * 256;
    mosaic.height = tileH * 256;
    const mctx = mosaic.getContext('2d');
    if (!mctx) return null;

    let fetchedCount = 0;
    const jobs: Promise<void>[] = [];
    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        jobs.push(
          (async () => {
            try {
              const resp = await fetch(tileUrlFn(z, tx, ty), { mode: 'cors' });
              if (!resp.ok) return;
              const blob = await resp.blob();
              if (blob.size < 600) return;
              const bmp = await createImageBitmap(blob);
              mctx.drawImage(bmp, (tx - tx0) * 256, (ty - ty0) * 256, 256, 256);
              bmp.close();
              fetchedCount++;
            } catch {
              // Ignore missing individual tiles
            }
          })()
        );
      }
    }
    await Promise.all(jobs);
    if (fetchedCount === 0) return null;

    const sx = (nw.fx - tx0) * 256;
    const sy = (nw.fy - ty0) * 256;
    const sw = Math.max(1, (se.fx - nw.fx) * 256);
    const sh = Math.max(1, (se.fy - nw.fy) * 256);

    const out = document.createElement('canvas');
    out.width = 512;
    out.height = 512;
    const octx = out.getContext('2d');
    if (!octx) return null;
    octx.drawImage(mosaic, sx, sy, sw, sh, 0, 0, 512, 512);
    return await createImageBitmap(out);
  } catch {
    return null;
  }
}

export async function loadCandidateTextures(
  candidate: CandidateRecord,
  header: PlmpHeader
): Promise<AerialBitmapMap> {
  const staticKeys: AerialLayerKey[] = ['ort_USA10', 'ort_old10', 'gazo1', 'seamlessphoto'];
  const entries = await Promise.all(
    staticKeys.map(async (key) => {
      const path = candidate.textures?.[key] ?? null;
      const bitmap = await fetchImageBitmapSafe(path);
      if (bitmap) return [key, bitmap] as const;
      // Live dynamic XYZ fallback from GSI Japan when static texture is absent
      const ext = key === 'gazo1' || key === 'seamlessphoto' ? 'jpg' : 'png';
      const zoom = key === 'seamlessphoto' ? 18 : 17;
      const liveBmp = await stitchLiveMercatorMosaic(
        candidate,
        header,
        zoom,
        (z, x, y) => `https://cyberjapandata.gsi.go.jp/xyz/${key}/${z}/${x}/${y}.${ext}`
      );
      return [key, liveBmp] as const;
    })
  );

  // Live Satellite + Full Konjakumap Time-Series (z=16 native!) + Historical/Leaf-Off Aerials + Meiji Wetland/Landform
  const [esriBmp, meijiBmp, taishoBmp, ww2Bmp, postwarBmp, gazo4Bmp, nendo2021Bmp, swaleBmp, gsiStdBmp] = await Promise.all([
    stitchLiveMercatorMosaic(
      candidate,
      header,
      18,
      (z, x, y) => `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${y}/${x}`
    ),
    stitchLiveMercatorMosaic(
      candidate,
      header,
      16,
      (z, x, y) => `https://ktgis.net/kjmapw/kjtilemap/hamamatsu/2man/${z}/${x}/${(1 << z) - y - 1}.png`
    ),
    stitchLiveMercatorMosaic(
      candidate,
      header,
      16,
      (z, x, y) => `https://ktgis.net/kjmapw/kjtilemap/hamamatsu/00/${z}/${x}/${(1 << z) - y - 1}.png`
    ),
    stitchLiveMercatorMosaic(
      candidate,
      header,
      16,
      (z, x, y) => `https://ktgis.net/kjmapw/kjtilemap/hamamatsu/01/${z}/${x}/${(1 << z) - y - 1}.png`
    ),
    stitchLiveMercatorMosaic(
      candidate,
      header,
      16,
      (z, x, y) => `https://ktgis.net/kjmapw/kjtilemap/hamamatsu/02/${z}/${x}/${(1 << z) - y - 1}.png`
    ),
    stitchLiveMercatorMosaic(
      candidate,
      header,
      17,
      (z, x, y) => `https://cyberjapandata.gsi.go.jp/xyz/gazo4/${z}/${x}/${y}.jpg`
    ),
    stitchLiveMercatorMosaic(
      candidate,
      header,
      18,
      (z, x, y) => `https://cyberjapandata.gsi.go.jp/xyz/nendophoto2021/${z}/${x}/${y}.png`
    ),
    (async () => {
      const sw = await stitchLiveMercatorMosaic(
        candidate,
        header,
        16,
        (z, x, y) => `https://cyberjapandata.gsi.go.jp/xyz/swale/${z}/${x}/${y}.png`
      );
      if (sw) return sw;
      return await stitchLiveMercatorMosaic(
        candidate,
        header,
        16,
        (z, x, y) => `https://cyberjapandata.gsi.go.jp/xyz/lcm25k_2012/${z}/${x}/${y}.png`
      );
    })(),
    stitchLiveMercatorMosaic(
      candidate,
      header,
      17,
      (z, x, y) => `https://cyberjapandata.gsi.go.jp/xyz/std/${z}/${x}/${y}.png`
    ),
  ]);

  return {
    ort_USA10: entries[0][1],
    ort_old10: entries[1][1],
    gazo1: entries[2][1],
    gazo4: gazo4Bmp,
    seamlessphoto: entries[3][1],
    nendo2021: nendo2021Bmp,
    esri_sat: esriBmp,
    meiji_map: meijiBmp ?? gsiStdBmp,
    taisho_map: taishoBmp,
    ww2_map: ww2Bmp,
    postwar_map: postwarBmp,
    swale_lcm: swaleBmp,
    gsi_std: gsiStdBmp,
  };
}

let basinCoverage: Promise<Uint8Array> | undefined;

async function coverageCutout(pack: PlmpPack, field?: FieldSupport): Promise<Float32Array> {
  const { nx, ny, x0, y0, dx } = pack.header;
  const local = new Float32Array(nx * ny);
  if (!field) return local.fill(-1);
  if (!basinCoverage) {
    basinCoverage = (async () => {
      const response = await fetch(resolveDataUrl('ground_coverage.u8.gz'), {cache: 'no-store'});
      if (!response.ok || !response.body) throw new Error('Ground coverage raster is missing');
      const bytes = new Uint8Array(await response.arrayBuffer());
      // Static hosts may already have decoded a gzip Content-Encoding.
      if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
      const expanded = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Uint8Array(await new Response(expanded).arrayBuffer());
    })().catch(err => { basinCoverage = undefined; throw err; });
  }
  const all = await basinCoverage;
  const [west, south, east, north] = field.bounds;
  const width = Math.round((east-west)/field.dx);
  const height = Math.round((north-south)/field.dx);
  const col = Math.round((x0-west)/dx), row = Math.round((y0-south)/dx);
  if (all.length !== width*height || dx !== field.dx || col < 0 || row < 0 ||
      col+nx > width || row+ny > height) throw new Error('Coverage and terrain grids do not align');
  for (let y = 0; y < ny; y++) {
    const start = (row+y)*width+col;
    local.set(all.subarray(start,start+nx), y*nx);
  }
  return local;
}

export async function loadCandidateData(
  candidate: CandidateRecord, field?: FieldSupport
): Promise<LoadedCandidateData> {
  if (!candidate.pack_file) {
    throw new Error(`Candidate ${candidate.candidate_id} has no pack_file`);
  }
  const pack = await fetchPlmpPack(candidate.pack_file);
  const textures = await loadCandidateTextures(candidate, pack.header);
  const ortUsa10Available = Boolean(textures.ort_USA10);
  return {
    candidate,
    pack,
    textures,
    ortUsa10Available,
    coverage: await coverageCutout(pack, field),
  };
}
