import { useMemo, useState } from 'react';
import './App.css';

function pseudoRandom(seed) {
  const x = Math.sin(seed) * 10000;
  return x - Math.floor(x);
}

function normalLikeNoise(seed) {
  let sum = 0;
  for (let i = 0; i < 12; i += 1) {
    sum += pseudoRandom(seed * 100 + i);
  }
  return sum - 6;
}

function trueFunction(x) {
  // 教材上は「真の構造」に相当する関数です。
  // 単純な多項式だけではなく、波の成分も少し混ぜています。
  return 0.28 * x ** 3 - 1.25 * x + 1.8 * Math.sin(1.7 * x) + 0.6 * Math.cos(2.4 * x);
}

function predictPolynomial(coefficients, x, degree) {
  let y = 0;
  for (let k = 0; k <= degree; k += 1) {
    y += coefficients[k] * x ** k;
  }
  return y;
}

function calculateRmse(data, coefficients, degree) {
  if (data.length === 0) return 0;

  const mse = data.reduce((sum, point) => {
    const yPred = predictPolynomial(coefficients, point.x, degree);
    return sum + (point.y - yPred) ** 2;
  }, 0) / data.length;

  return Math.sqrt(mse);
}

function solveLinearSystem(matrix, vector) {
  const n = vector.length;
  const augmented = matrix.map((row, i) => [...row, vector[i]]);

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;

    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(augmented[row][col]) > Math.abs(augmented[pivotRow][col])) {
        pivotRow = row;
      }
    }

    [augmented[col], augmented[pivotRow]] = [augmented[pivotRow], augmented[col]];

    const pivot = augmented[col][col];
    if (Math.abs(pivot) < 1e-12) return null;

    for (let j = col; j <= n; j += 1) {
      augmented[col][j] /= pivot;
    }

    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;

      const factor = augmented[row][col];
      for (let j = col; j <= n; j += 1) {
        augmented[row][j] -= factor * augmented[col][j];
      }
    }
  }

  return augmented.map((row) => row[n]);
}

function calculatePolynomialLeastSquares(data, degree) {
  if (data.length === 0) return null;

  const size = degree + 1;
  const matrix = Array.from({ length: size }, () => Array(size).fill(0));
  const vector = Array(size).fill(0);

  for (const point of data) {
    const powers = Array(size * 2).fill(1);

    for (let k = 1; k < powers.length; k += 1) {
      powers[k] = powers[k - 1] * point.x;
    }

    for (let row = 0; row < size; row += 1) {
      for (let col = 0; col < size; col += 1) {
        matrix[row][col] += powers[row + col];
      }
      vector[row] += point.y * powers[row];
    }
  }

  return solveLinearSystem(matrix, vector);
}

function superscriptNumber(n) {
  const chars = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵' };
  return String(n)
    .split('')
    .map((ch) => chars[ch] ?? ch)
    .join('');
}

function termLabel(k) {
  if (k === 0) return '定数項';
  if (k === 1) return 'x の係数';
  return `x${superscriptNumber(k)} の係数`;
}

function formulaText(coefficients, degree, digits = 2) {
  const terms = [];

  for (let k = degree; k >= 0; k -= 1) {
    const value = coefficients[k] ?? 0;
    const absValue = Math.abs(value).toFixed(digits);
    const sign = value >= 0 ? '+' : '−';

    let variable = '';
    if (k === 1) variable = 'x';
    if (k >= 2) variable = `x${superscriptNumber(k)}`;

    if (terms.length === 0) {
      terms.push(`${value < 0 ? '−' : ''}${absValue}${variable}`);
    } else {
      terms.push(`${sign} ${absValue}${variable}`);
    }
  }

  return `y = ${terms.join(' ')}`;
}

function DegreeButtons({ label, value, onChange }) {
  return (
    <div className="controlBlock">
      <div className="controlLabel">{label}</div>
      <div className="degreeGrid">
        {[1, 2, 3, 4, 5].map((degree) => (
          <button
            key={degree}
            className={`smallButton ${value === degree ? 'active' : ''}`}
            type="button"
            onClick={() => onChange(degree)}
          >
            {degree}次
          </button>
        ))}
      </div>
    </div>
  );
}

function CompactSlider({ label, value, min, max, step, onChange }) {
  const digits = step < 0.1 ? 2 : step < 1 ? 1 : 0;

  return (
    <div className="sliderBlock">
      <div className="sliderHeader">
        <label>{label}</label>
        <span className="valueBadge">{Number(value).toFixed(digits)}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  );
}

function IconButton({ children, variant = 'primary', onClick }) {
  return (
    <button className={`actionButton ${variant}`} type="button" onClick={onClick}>
      {children}
    </button>
  );
}

export default function App() {
  const [manualDegree, setManualDegree] = useState(3);
  const [leastSquaresDegree, setLeastSquaresDegree] = useState(3);
  const [coefficients, setCoefficients] = useState([0, 0, 0, 0, 0, 0]);
  const [sampleSize, setSampleSize] = useState(45);
  const [noise, setNoise] = useState(0.7);
  const [dataSeed, setDataSeed] = useState(1);
  const [leastSquaresModel, setLeastSquaresModel] = useState(null);
  const [showTrueFunction, setShowTrueFunction] = useState(true);

  const width = 680;
  const height = 520;
  const padding = 48;
  const xMin = -3.2;
  const xMax = 3.2;
  const yMin = -7;
  const yMax = 7;

  const xToSvg = (x) => padding + ((x - xMin) / (xMax - xMin)) * (width - padding * 2);
  const yToSvg = (y) => height - padding - ((y - yMin) / (yMax - yMin)) * (height - padding * 2);

  const makeModelPoints = (modelCoefficients, degree) => {
    const result = [];
    const steps = 260;

    for (let i = 0; i <= steps; i += 1) {
      const x = xMin + (i / steps) * (xMax - xMin);
      const y = predictPolynomial(modelCoefficients, x, degree);
      result.push(`${xToSvg(x)},${yToSvg(y)}`);
    }

    return result.join(' ');
  };

  const data = useMemo(() => {
    const result = [];

    for (let i = 0; i < sampleSize; i += 1) {
      const r = pseudoRandom(dataSeed * 1000 + i);
      const x = xMin + r * (xMax - xMin);
      const yTrue = trueFunction(x);
      const y = yTrue + noise * normalLikeNoise(dataSeed * 2000 + i);
      result.push({ x, y, yTrue });
    }

    return result;
  }, [sampleSize, noise, dataSeed]);

  const manualPoints = useMemo(
    () => makeModelPoints(coefficients, manualDegree),
    [coefficients, manualDegree]
  );

  const trueFunctionPoints = useMemo(() => {
    const result = [];
    const steps = 260;

    for (let i = 0; i <= steps; i += 1) {
      const x = xMin + (i / steps) * (xMax - xMin);
      result.push(`${xToSvg(x)},${yToSvg(trueFunction(x))}`);
    }

    return result.join(' ');
  }, []);

  const leastSquaresPoints = useMemo(
    () => (leastSquaresModel ? makeModelPoints(leastSquaresModel.coefficients, leastSquaresModel.degree) : ''),
    [leastSquaresModel]
  );

  const manualRmse = useMemo(
    () => calculateRmse(data, coefficients, manualDegree),
    [data, coefficients, manualDegree]
  );

  const leastSquaresRmse = useMemo(
    () => (leastSquaresModel ? calculateRmse(data, leastSquaresModel.coefficients, leastSquaresModel.degree) : null),
    [data, leastSquaresModel]
  );

  const updateCoefficient = (index, value) => {
    setCoefficients((prev) => {
      const next = [...prev];
      next[index] = value;
      return next;
    });
  };

  const reset = () => {
    setManualDegree(3);
    setLeastSquaresDegree(3);
    setCoefficients([0, 0, 0, 0, 0, 0]);
    setSampleSize(45);
    setNoise(0.7);
    setDataSeed(1);
    setLeastSquaresModel(null);
    setShowTrueFunction(true);
  };

  const regenerateData = () => {
    setDataSeed((prev) => prev + 1);
    setLeastSquaresModel(null);
  };

  const runLeastSquares = () => {
    const result = calculatePolynomialLeastSquares(data, leastSquaresDegree);
    if (!result) return;
    setLeastSquaresModel({ degree: leastSquaresDegree, coefficients: result });
  };

  const gridLines = [];
  for (let x = -3; x <= 3; x += 1) {
    gridLines.push(
      <line
        key={`grid-x-${x}`}
        x1={xToSvg(x)}
        y1={yToSvg(yMin)}
        x2={xToSvg(x)}
        y2={yToSvg(yMax)}
        className="gridLine"
      />
    );
  }

  for (let y = -6; y <= 6; y += 2) {
    gridLines.push(
      <line
        key={`grid-y-${y}`}
        x1={xToSvg(xMin)}
        y1={yToSvg(y)}
        x2={xToSvg(xMax)}
        y2={yToSvg(y)}
        className="gridLine"
      />
    );
  }

  const tickLabels = [];
  for (let x = -3; x <= 3; x += 1) {
    if (x !== 0) {
      tickLabels.push(
        <text key={`x-label-${x}`} x={xToSvg(x)} y={yToSvg(0) + 18} textAnchor="middle" className="tickLabel">
          {x}
        </text>
      );
    }
  }

  for (let y = -6; y <= 6; y += 2) {
    if (y !== 0) {
      tickLabels.push(
        <text key={`y-label-${y}`} x={xToSvg(0) - 12} y={yToSvg(y) + 4} textAnchor="end" className="tickLabel">
          {y}
        </text>
      );
    }
  }

  return (
    <div className="appShell">
      <div className="appInner">
        <header className="header">
          <div>
            <h1>多項式モデル・シミュレータ</h1>
            <p>次数と係数を調整し、複雑な非線形データに多項式モデルを当てはめます。</p>
          </div>

          <div className="legend">
            <span><i className="legendLine manual" />手動モデル</span>
            <span><i className="legendLine leastSquares" />最小二乗法</span>
            <span><i className="legendLine trueFunction" />真の関数</span>
            <span><i className="legendDot" />データ</span>
          </div>
        </header>

        <main className="mainGrid">
          <section className="plotCard">
            <svg viewBox={`0 0 ${width} ${height}`} className="plotSvg" role="img" aria-label="Polynomial regression simulator plot">
              {gridLines}

              <line x1={xToSvg(xMin)} y1={yToSvg(0)} x2={xToSvg(xMax)} y2={yToSvg(0)} className="axisLine" />
              <line x1={xToSvg(0)} y1={yToSvg(yMin)} x2={xToSvg(0)} y2={yToSvg(yMax)} className="axisLine" />

              {tickLabels}

              <text x={xToSvg(xMax) + 16} y={yToSvg(0) + 5} className="axisLabel">x</text>
              <text x={xToSvg(0) - 5} y={yToSvg(yMax) - 16} className="axisLabel">y</text>

              {showTrueFunction && (
                <polyline points={trueFunctionPoints} fill="none" className="trueFunctionCurve" />
              )}

              {data.map((point, index) => (
                <circle key={`data-${index}`} cx={xToSvg(point.x)} cy={yToSvg(point.y)} r="4.3" className="dataPoint" />
              ))}

              {leastSquaresModel && (
                <polyline points={leastSquaresPoints} fill="none" className="leastSquaresCurve" />
              )}

              <polyline points={manualPoints} fill="none" className="manualCurve" />
            </svg>
          </section>

          <aside className="sidePanel">
            <section className="panelCard">
              <DegreeButtons
                label="手動モデルの次数"
                value={manualDegree}
                onChange={(degree) => {
                  setManualDegree(degree);
                  setLeastSquaresModel(null);
                }}
              />

              <DegreeButtons
                label="最小二乗法で使う次数"
                value={leastSquaresDegree}
                onChange={(degree) => {
                  setLeastSquaresDegree(degree);
                  setLeastSquaresModel(null);
                }}
              />

              <div className="sliderGrid">
                {Array.from({ length: manualDegree + 1 }, (_, k) => (
                  <CompactSlider
                    key={k}
                    label={`a${k}：${termLabel(k)}`}
                    value={coefficients[k]}
                    min={k <= 1 ? -4 : -2}
                    max={k <= 1 ? 4 : 2}
                    step={0.05}
                    onChange={(value) => updateCoefficient(k, value)}
                  />
                ))}

                <CompactSlider
                  label="サンプルサイズ"
                  value={sampleSize}
                  min={10}
                  max={200}
                  step={5}
                  onChange={(value) => {
                    setSampleSize(value);
                    setLeastSquaresModel(null);
                  }}
                />

                <CompactSlider
                  label="ノイズ"
                  value={noise}
                  min={0}
                  max={2.5}
                  step={0.05}
                  onChange={(value) => {
                    setNoise(value);
                    setLeastSquaresModel(null);
                  }}
                />
              </div>

              <div className="buttonGrid">
                <IconButton onClick={runLeastSquares}>✨ 最小二乗法</IconButton>
                <IconButton variant="secondary" onClick={regenerateData}>↻ 再生成</IconButton>
                <IconButton variant="secondary" onClick={reset}>↺ 初期値</IconButton>
              </div>

              <button
                type="button"
                className={`toggleTrueButton ${showTrueFunction ? 'on' : ''}`}
                onClick={() => setShowTrueFunction((prev) => !prev)}
              >
                {showTrueFunction ? '真の関数を非表示にする' : '真の関数を表示する'}
              </button>
            </section>

            <section className="panelCard resultCard">
              <div className="formulaBox">{formulaText(coefficients, manualDegree, 2)}</div>

              <div className="metricGrid">
                <div className="metric manualMetric">
                  <div className="metricLabel">手動RMSE</div>
                  <div className="metricValue">{manualRmse.toFixed(3)}</div>
                </div>

                <div className="metric leastSquaresMetric">
                  <div className="metricLabel">最小二乗RMSE</div>
                  <div className="metricValue">{leastSquaresRmse === null ? '—' : leastSquaresRmse.toFixed(3)}</div>
                </div>
              </div>

              {leastSquaresModel ? (
                <div className="leastSquaresBox">
                  <div className="leastSquaresTitle">最小二乗法モデル：{leastSquaresModel.degree}次多項式</div>
                  <div className="leastSquaresFormula">
                    {formulaText(leastSquaresModel.coefficients, leastSquaresModel.degree, 3)}
                  </div>
                </div>
              ) : (
                <div className="noteBox">
                  「最小二乗法」ボタンを押すと、選択した次数の多項式回帰モデルを表示します。
                </div>
              )}

              <div className="descriptionBox">
                次数を上げるほど複雑な曲線を表現できます。ただし、ノイズまで追いかけると、見かけ上のRMSEは小さくても過学習に近い状態になります。
              </div>
            </section>
          </aside>
        </main>
      </div>
    </div>
  );
}
