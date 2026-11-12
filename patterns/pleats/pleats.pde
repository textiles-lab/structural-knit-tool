// Grid Dimensions
int w = 50;
int h = 63;

// Design Parameters
float angle =90;         // Options: 0, 15, 30, 45, 60, 75, 90
int pleatSpacing = 1;     // Distance between a Peak and a Valley
int lineWidth = 1;         // Thickness of the lines (Color 0 or 2)
float stitchRatio = 1.25;  // 1.25W : 1H

void setup() {
  size(500, 630); // 10x Scale for preview
  noSmooth();     
  noLoop();
}

void draw() {
  PGraphics pg = createGraphics(w, h);
  pg.beginDraw();
  pg.noSmooth();
  pg.background(128); // Color 1: Grey (The "Gap" / Interlock)
  
  // Angle compensation for 1.25:1 gauge
  float adjAngle = atan(tan(radians(angle)) * stitchRatio);
  
  // Iterate through pleat positions
  for (int i = -100; i < 100; i++) {
    float offset = i * pleatSpacing;
    
    // Alternation Logic: Even indices are Black, Odd are White
    if (i % 2 == 0) {
      pg.stroke(0);   // Color 0: Front Bed (Peak)
    } else {
      pg.stroke(255); // Color 2: Back Bed (Valley)
    }
    
    pg.strokeWeight(lineWidth);
    drawInfiniteLine(pg, adjAngle, offset);
  }
  pg.endDraw();
  
  // Preview
  image(pg, 0, 0, width, height);
  
  // Save
  pg.save("ribs/vertical" +lineWidth+ ".png");
  println("Pattern Saved: Black line -> Grey Gap -> White line");
}

void drawInfiniteLine(PGraphics p, float a, float off) {
  float x1 = -w;
  float y1 = (x1 * sin(a) + off) / cos(a);
  float x2 = w * 2;
  float y2 = (x2 * sin(a) + off) / cos(a);
  p.line(x1, y1, x2, y2);
}
