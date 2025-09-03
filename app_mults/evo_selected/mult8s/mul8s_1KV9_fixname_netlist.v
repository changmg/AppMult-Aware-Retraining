/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Fri Aug 15 21:15:17 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n209, n210, n211, n212, n213, n214, n215, n216, n217, n218, n219,
         n220, n221, n222, n223, n224, n225, n226, n227, n228, n229, n230,
         n231, n232, n233, n234, n235, n236, n237, \out[0] , n239, n240, n241,
         n242, n243, n244, n245, n246, n247, n248, n249, n250, n251, n252,
         n253, n254, n255, n256, n257, n258, n259, n260, n261, n262, n263,
         n264, n265, n266, n267, n268, n269, n270, n271, n272, n273, n274,
         n275, n276, n277, n278, n279, n280, n281, n282, n283, n284, n285,
         n286, n287, n288, n289, n290, n291, n292, n293, n294, n295, n296,
         n297, n298, n299, n300, n301, n302, n303, n304, n305, n306, n307,
         n308, n309, n310, n311, n312, n313, n314, n315, n316, n317, n318,
         n319, n320, n321, n322, n323, n324, n325, n326, n327, n328, n329,
         n330, n331, n332, n333, n334, n335, n336, n337, n338, n339, n340,
         n341, n342, n343, n344, n345, n346, n347, n348, n349, n350, n351,
         n352, n353, n354, n355, n356, n357, n358, n359, n360, n361, n362,
         n363, n364, n365, n366, n367, n368, n369, n370, n371, n372, n373,
         n374, n375, n376, n377, n378, n379, n380, n381, n382, n383, n384,
         n385, n386, n387, n388, n389, n390, n391, n392, n393, n394, n395,
         n396, n397, n398, n399, n400, n401, n402, n403, n404, n405, n406,
         n407, n408, n409, n410, n411, n412, n413, n414, n415, n416, n417,
         n418, n419, n420, n421, n422, n423, n424, n425, n426, n427, n428,
         n429, n430, n431, n432, n433, n434, n435, n436, n437, n438, n439,
         n440, n441, n442, n443, n444, n445, n446, n447, n448, n449;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[2] = \out[0] ;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n231), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n230), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n229), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n228), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n227), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n226), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n224), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n223), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n222), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n221), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n220), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n219), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n218), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n217), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n216), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n215), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n214), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n236), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n213), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n235), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n212), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n234), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n233), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n232), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n211), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n237), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n210), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n209), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n225), .CLK(clk), .QN(in_reg[1])
         );
  TIELOx1_ASAP7_75t_R U241 ( .L(\out[0] ) );
  AOI22xp33_ASAP7_75t_R U242 ( .A1(in_reg[1]), .A2(w_reg[4]), .B1(in_reg[0]), 
        .B2(w_reg[5]), .Y(n245) );
  OAI22xp33_ASAP7_75t_R U243 ( .A1(n258), .A2(n257), .B1(n287), .B2(n289), .Y(
        n259) );
  OAI21xp33_ASAP7_75t_R U244 ( .A1(n331), .A2(n324), .B(n323), .Y(n345) );
  OAI21xp33_ASAP7_75t_R U245 ( .A1(n322), .A2(n324), .B(n331), .Y(n323) );
  AOI21xp33_ASAP7_75t_R U246 ( .A1(w_reg[7]), .A2(in_reg[5]), .B(n323), .Y(
        n408) );
  OAI22xp33_ASAP7_75t_R U247 ( .A1(n329), .A2(n243), .B1(n284), .B2(n255), .Y(
        n241) );
  AOI21xp33_ASAP7_75t_R U248 ( .A1(w_reg[7]), .A2(in_reg[6]), .B(n409), .Y(
        n423) );
  INVxp33_ASAP7_75t_R U249 ( .A(in[1]), .Y(n225) );
  INVxp33_ASAP7_75t_R U250 ( .A(in[7]), .Y(n231) );
  INVxp33_ASAP7_75t_R U251 ( .A(in[6]), .Y(n230) );
  INVxp33_ASAP7_75t_R U252 ( .A(in[5]), .Y(n229) );
  INVxp33_ASAP7_75t_R U253 ( .A(in[4]), .Y(n228) );
  INVxp33_ASAP7_75t_R U254 ( .A(in[3]), .Y(n227) );
  INVxp33_ASAP7_75t_R U255 ( .A(in[2]), .Y(n226) );
  INVxp33_ASAP7_75t_R U256 ( .A(in[0]), .Y(n224) );
  INVxp33_ASAP7_75t_R U257 ( .A(w[7]), .Y(n223) );
  INVxp33_ASAP7_75t_R U258 ( .A(w[6]), .Y(n222) );
  INVxp33_ASAP7_75t_R U259 ( .A(w[5]), .Y(n221) );
  INVxp33_ASAP7_75t_R U260 ( .A(w[4]), .Y(n220) );
  INVxp33_ASAP7_75t_R U261 ( .A(w[3]), .Y(n219) );
  INVxp33_ASAP7_75t_R U262 ( .A(w[2]), .Y(n218) );
  INVxp33_ASAP7_75t_R U263 ( .A(w[1]), .Y(n217) );
  INVxp33_ASAP7_75t_R U264 ( .A(w[0]), .Y(n216) );
  AND2x2_ASAP7_75t_R U265 ( .A(in_reg[7]), .B(w_reg[0]), .Y(n422) );
  NAND2xp33_ASAP7_75t_R U266 ( .A(in_reg[2]), .B(w_reg[2]), .Y(n243) );
  NAND2xp33_ASAP7_75t_R U267 ( .A(in_reg[0]), .B(w_reg[4]), .Y(n244) );
  NAND2xp33_ASAP7_75t_R U268 ( .A(in_reg[1]), .B(w_reg[3]), .Y(n239) );
  NOR2xp33_ASAP7_75t_R U269 ( .A(n244), .B(n239), .Y(n246) );
  AO21x1_ASAP7_75t_R U270 ( .A1(n244), .A2(n239), .B(n246), .Y(n242) );
  NAND4xp25_ASAP7_75t_R U271 ( .A(in_reg[1]), .B(in_reg[0]), .C(w_reg[2]), .D(
        w_reg[3]), .Y(n262) );
  FAx1_ASAP7_75t_R U272 ( .A(n243), .B(n242), .CI(n262), .SN(n240) );
  INVxp33_ASAP7_75t_R U273 ( .A(n240), .Y(n261) );
  NAND2xp33_ASAP7_75t_R U274 ( .A(in_reg[3]), .B(w_reg[1]), .Y(n260) );
  INVxp33_ASAP7_75t_R U275 ( .A(in_reg[1]), .Y(n329) );
  INVxp33_ASAP7_75t_R U276 ( .A(in_reg[0]), .Y(n284) );
  NAND2xp33_ASAP7_75t_R U277 ( .A(in_reg[2]), .B(w_reg[3]), .Y(n255) );
  NAND3xp33_ASAP7_75t_R U278 ( .A(n262), .B(n241), .C(w_reg[1]), .Y(n265) );
  MAJIxp5_ASAP7_75t_R U279 ( .A(n261), .B(n260), .C(n265), .Y(n271) );
  INVxp33_ASAP7_75t_R U280 ( .A(n271), .Y(n247) );
  NAND2xp33_ASAP7_75t_R U281 ( .A(in_reg[4]), .B(w_reg[1]), .Y(n270) );
  NAND2xp33_ASAP7_75t_R U282 ( .A(in_reg[3]), .B(w_reg[2]), .Y(n250) );
  MAJIxp5_ASAP7_75t_R U283 ( .A(n243), .B(n242), .C(n262), .Y(n248) );
  NAND2xp33_ASAP7_75t_R U284 ( .A(in_reg[1]), .B(w_reg[5]), .Y(n256) );
  NOR2xp33_ASAP7_75t_R U285 ( .A(n256), .B(n244), .Y(n289) );
  NOR2xp33_ASAP7_75t_R U286 ( .A(n289), .B(n245), .Y(n252) );
  INVxp33_ASAP7_75t_R U287 ( .A(n246), .Y(n253) );
  FAx1_ASAP7_75t_R U288 ( .A(n252), .B(n255), .CI(n253), .SN(n249) );
  FAx1_ASAP7_75t_R U289 ( .A(n250), .B(n248), .CI(n249), .SN(n269) );
  MAJIxp5_ASAP7_75t_R U290 ( .A(n247), .B(n270), .C(n269), .Y(n274) );
  INVxp33_ASAP7_75t_R U291 ( .A(n248), .Y(n251) );
  MAJIxp5_ASAP7_75t_R U292 ( .A(n251), .B(n250), .C(n249), .Y(n278) );
  INVxp33_ASAP7_75t_R U293 ( .A(n252), .Y(n254) );
  MAJIxp5_ASAP7_75t_R U294 ( .A(n255), .B(n254), .C(n253), .Y(n281) );
  NAND2xp33_ASAP7_75t_R U295 ( .A(in_reg[3]), .B(w_reg[3]), .Y(n280) );
  AND2x2_ASAP7_75t_R U296 ( .A(in_reg[2]), .B(w_reg[4]), .Y(n288) );
  INVxp33_ASAP7_75t_R U297 ( .A(n289), .Y(n258) );
  NAND4xp25_ASAP7_75t_R U298 ( .A(in_reg[1]), .B(w_reg[6]), .C(in_reg[0]), .D(
        w_reg[5]), .Y(n304) );
  INVxp33_ASAP7_75t_R U299 ( .A(n304), .Y(n257) );
  INVxp33_ASAP7_75t_R U300 ( .A(w_reg[6]), .Y(n305) );
  O2A1O1Ixp33_ASAP7_75t_R U301 ( .A1(n284), .A2(n305), .B(n256), .C(n257), .Y(
        n287) );
  HAxp5_ASAP7_75t_R U302 ( .A(n288), .B(n259), .SN(n283) );
  FAx1_ASAP7_75t_R U303 ( .A(n281), .B(n280), .CI(n283), .SN(n277) );
  NAND2xp33_ASAP7_75t_R U304 ( .A(in_reg[4]), .B(w_reg[2]), .Y(n276) );
  FAx1_ASAP7_75t_R U305 ( .A(n278), .B(n277), .CI(n276), .SN(n273) );
  NAND2xp33_ASAP7_75t_R U306 ( .A(in_reg[5]), .B(w_reg[1]), .Y(n272) );
  FAx1_ASAP7_75t_R U307 ( .A(n274), .B(n273), .CI(n272), .SN(n444) );
  AND2x2_ASAP7_75t_R U308 ( .A(in_reg[6]), .B(w_reg[0]), .Y(n443) );
  FAx1_ASAP7_75t_R U309 ( .A(n261), .B(n260), .CI(n265), .SN(n446) );
  INVxp33_ASAP7_75t_R U310 ( .A(in_reg[4]), .Y(n324) );
  INVxp33_ASAP7_75t_R U311 ( .A(w_reg[0]), .Y(n267) );
  NOR2xp33_ASAP7_75t_R U312 ( .A(n324), .B(n267), .Y(n445) );
  INVxp33_ASAP7_75t_R U313 ( .A(in_reg[3]), .Y(n268) );
  INVxp33_ASAP7_75t_R U314 ( .A(n262), .Y(n264) );
  AOI22xp33_ASAP7_75t_R U315 ( .A1(in_reg[1]), .A2(w_reg[2]), .B1(in_reg[0]), 
        .B2(w_reg[3]), .Y(n263) );
  NOR2xp33_ASAP7_75t_R U316 ( .A(n264), .B(n263), .Y(n266) );
  A2O1A1Ixp33_ASAP7_75t_R U317 ( .A1(w_reg[1]), .A2(in_reg[2]), .B(n266), .C(
        n265), .Y(n449) );
  NOR3xp33_ASAP7_75t_R U318 ( .A(n268), .B(n267), .C(n449), .Y(n447) );
  MAJIxp5_ASAP7_75t_R U319 ( .A(n446), .B(n445), .C(n447), .Y(n320) );
  FAx1_ASAP7_75t_R U320 ( .A(n271), .B(n270), .CI(n269), .SN(n318) );
  NAND2xp33_ASAP7_75t_R U321 ( .A(in_reg[5]), .B(w_reg[0]), .Y(n319) );
  MAJIxp5_ASAP7_75t_R U322 ( .A(n320), .B(n318), .C(n319), .Y(n442) );
  MAJIxp5_ASAP7_75t_R U323 ( .A(n444), .B(n443), .C(n442), .Y(n421) );
  INVxp33_ASAP7_75t_R U324 ( .A(n272), .Y(n275) );
  MAJIxp5_ASAP7_75t_R U325 ( .A(n275), .B(n274), .C(n273), .Y(n314) );
  INVxp33_ASAP7_75t_R U326 ( .A(n314), .Y(n295) );
  NAND2xp33_ASAP7_75t_R U327 ( .A(in_reg[5]), .B(w_reg[2]), .Y(n297) );
  INVxp33_ASAP7_75t_R U328 ( .A(n276), .Y(n279) );
  MAJIxp5_ASAP7_75t_R U329 ( .A(n279), .B(n278), .C(n277), .Y(n298) );
  INVxp33_ASAP7_75t_R U330 ( .A(n298), .Y(n294) );
  INVxp33_ASAP7_75t_R U331 ( .A(n280), .Y(n282) );
  MAJIxp5_ASAP7_75t_R U332 ( .A(n283), .B(n282), .C(n281), .Y(n310) );
  INVxp33_ASAP7_75t_R U333 ( .A(n310), .Y(n293) );
  NAND2xp33_ASAP7_75t_R U334 ( .A(in_reg[4]), .B(w_reg[3]), .Y(n311) );
  NAND2xp33_ASAP7_75t_R U335 ( .A(w_reg[7]), .B(in_reg[0]), .Y(n285) );
  INVxp33_ASAP7_75t_R U336 ( .A(w_reg[7]), .Y(n322) );
  OAI211xp5_ASAP7_75t_R U337 ( .A1(n322), .A2(n284), .B(in_reg[1]), .C(
        w_reg[6]), .Y(n326) );
  A2O1A1Ixp33_ASAP7_75t_R U338 ( .A1(w_reg[6]), .A2(in_reg[1]), .B(n285), .C(
        n326), .Y(n302) );
  INVxp33_ASAP7_75t_R U339 ( .A(n302), .Y(n286) );
  NAND2xp33_ASAP7_75t_R U340 ( .A(in_reg[2]), .B(w_reg[5]), .Y(n303) );
  FAx1_ASAP7_75t_R U341 ( .A(n286), .B(n304), .CI(n303), .SN(n299) );
  INVxp33_ASAP7_75t_R U342 ( .A(n299), .Y(n291) );
  MAJIxp5_ASAP7_75t_R U343 ( .A(n289), .B(n288), .C(n287), .Y(n301) );
  INVxp33_ASAP7_75t_R U344 ( .A(n301), .Y(n290) );
  NAND2xp33_ASAP7_75t_R U345 ( .A(in_reg[3]), .B(w_reg[4]), .Y(n300) );
  FAx1_ASAP7_75t_R U346 ( .A(n291), .B(n290), .CI(n300), .SN(n292) );
  INVxp33_ASAP7_75t_R U347 ( .A(n292), .Y(n309) );
  FAx1_ASAP7_75t_R U348 ( .A(n293), .B(n311), .CI(n309), .SN(n296) );
  FAx1_ASAP7_75t_R U349 ( .A(n297), .B(n294), .CI(n296), .SN(n313) );
  NAND2xp33_ASAP7_75t_R U350 ( .A(in_reg[6]), .B(w_reg[1]), .Y(n312) );
  FAx1_ASAP7_75t_R U351 ( .A(n295), .B(n313), .CI(n312), .SN(n419) );
  MAJIxp5_ASAP7_75t_R U352 ( .A(n422), .B(n421), .C(n419), .Y(n317) );
  NAND2xp33_ASAP7_75t_R U353 ( .A(in_reg[7]), .B(w_reg[1]), .Y(n392) );
  MAJIxp5_ASAP7_75t_R U354 ( .A(n298), .B(n297), .C(n296), .Y(n384) );
  MAJIxp5_ASAP7_75t_R U355 ( .A(n301), .B(n300), .C(n299), .Y(n353) );
  MAJIxp5_ASAP7_75t_R U356 ( .A(n304), .B(n303), .C(n302), .Y(n339) );
  NAND2xp33_ASAP7_75t_R U357 ( .A(in_reg[2]), .B(w_reg[6]), .Y(n325) );
  OAI321xp33_ASAP7_75t_R U358 ( .A1(in_reg[0]), .A2(n322), .A3(n305), .B1(
        w_reg[7]), .B2(w_reg[6]), .C(in_reg[1]), .Y(n306) );
  XOR2xp5_ASAP7_75t_R U359 ( .A(n325), .B(n306), .Y(n338) );
  NAND2xp33_ASAP7_75t_R U360 ( .A(in_reg[3]), .B(w_reg[5]), .Y(n337) );
  FAx1_ASAP7_75t_R U361 ( .A(n339), .B(n338), .CI(n337), .SN(n307) );
  INVxp33_ASAP7_75t_R U362 ( .A(n307), .Y(n355) );
  NAND2xp33_ASAP7_75t_R U363 ( .A(in_reg[4]), .B(w_reg[4]), .Y(n354) );
  FAx1_ASAP7_75t_R U364 ( .A(n353), .B(n355), .CI(n354), .SN(n308) );
  INVxp33_ASAP7_75t_R U365 ( .A(n308), .Y(n376) );
  MAJIxp5_ASAP7_75t_R U366 ( .A(n311), .B(n310), .C(n309), .Y(n378) );
  NAND2xp33_ASAP7_75t_R U367 ( .A(in_reg[5]), .B(w_reg[3]), .Y(n375) );
  FAx1_ASAP7_75t_R U368 ( .A(n376), .B(n378), .CI(n375), .SN(n383) );
  NAND2xp33_ASAP7_75t_R U369 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n381) );
  FAx1_ASAP7_75t_R U370 ( .A(n384), .B(n383), .CI(n381), .SN(n393) );
  INVxp33_ASAP7_75t_R U371 ( .A(n393), .Y(n315) );
  MAJIxp5_ASAP7_75t_R U372 ( .A(n314), .B(n313), .C(n312), .Y(n391) );
  FAx1_ASAP7_75t_R U373 ( .A(n392), .B(n315), .CI(n391), .SN(n316) );
  NAND2xp33_ASAP7_75t_R U374 ( .A(n317), .B(n316), .Y(n415) );
  OAI21xp33_ASAP7_75t_R U375 ( .A1(n317), .A2(n316), .B(n415), .Y(n233) );
  INVxp33_ASAP7_75t_R U376 ( .A(n318), .Y(n321) );
  FAx1_ASAP7_75t_R U377 ( .A(n321), .B(n320), .CI(n319), .SN(n237) );
  OAI31xp33_ASAP7_75t_R U378 ( .A1(in_reg[3]), .A2(in_reg[1]), .A3(in_reg[2]), 
        .B(w_reg[7]), .Y(n331) );
  AOI21xp33_ASAP7_75t_R U379 ( .A1(n323), .A2(in_reg[5]), .B(n408), .Y(n406)
         );
  NAND2xp33_ASAP7_75t_R U380 ( .A(in_reg[5]), .B(w_reg[6]), .Y(n347) );
  NAND2xp33_ASAP7_75t_R U381 ( .A(in_reg[4]), .B(w_reg[6]), .Y(n334) );
  INVxp33_ASAP7_75t_R U382 ( .A(n334), .Y(n333) );
  NAND2xp33_ASAP7_75t_R U383 ( .A(w_reg[7]), .B(in_reg[1]), .Y(n327) );
  MAJIxp5_ASAP7_75t_R U384 ( .A(n327), .B(n326), .C(n325), .Y(n342) );
  INVxp33_ASAP7_75t_R U385 ( .A(n342), .Y(n328) );
  INVxp33_ASAP7_75t_R U386 ( .A(in_reg[2]), .Y(n330) );
  OAI221xp5_ASAP7_75t_R U387 ( .A1(in_reg[1]), .A2(in_reg[2]), .B1(n329), .B2(
        n330), .C(w_reg[7]), .Y(n343) );
  NAND2xp33_ASAP7_75t_R U388 ( .A(in_reg[3]), .B(w_reg[6]), .Y(n341) );
  MAJIxp5_ASAP7_75t_R U389 ( .A(n328), .B(n343), .C(n341), .Y(n336) );
  NAND2xp33_ASAP7_75t_R U390 ( .A(n330), .B(n329), .Y(n332) );
  AOI21xp33_ASAP7_75t_R U391 ( .A1(n332), .A2(in_reg[3]), .B(n331), .Y(n335)
         );
  MAJIxp5_ASAP7_75t_R U392 ( .A(n333), .B(n336), .C(n335), .Y(n346) );
  MAJIxp5_ASAP7_75t_R U393 ( .A(n347), .B(n345), .C(n346), .Y(n407) );
  NAND2xp33_ASAP7_75t_R U394 ( .A(in_reg[6]), .B(w_reg[6]), .Y(n404) );
  FAx1_ASAP7_75t_R U395 ( .A(n406), .B(n407), .CI(n404), .SN(n368) );
  FAx1_ASAP7_75t_R U396 ( .A(n336), .B(n335), .CI(n334), .SN(n351) );
  NAND2xp33_ASAP7_75t_R U397 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n349) );
  INVxp33_ASAP7_75t_R U398 ( .A(n349), .Y(n344) );
  INVxp33_ASAP7_75t_R U399 ( .A(n337), .Y(n340) );
  MAJIxp5_ASAP7_75t_R U400 ( .A(n340), .B(n339), .C(n338), .Y(n357) );
  FAx1_ASAP7_75t_R U401 ( .A(n343), .B(n342), .CI(n341), .SN(n360) );
  NAND2xp33_ASAP7_75t_R U402 ( .A(in_reg[4]), .B(w_reg[5]), .Y(n358) );
  MAJIxp5_ASAP7_75t_R U403 ( .A(n357), .B(n360), .C(n358), .Y(n350) );
  MAJIxp5_ASAP7_75t_R U404 ( .A(n351), .B(n344), .C(n350), .Y(n363) );
  NAND2xp33_ASAP7_75t_R U405 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n365) );
  INVxp33_ASAP7_75t_R U406 ( .A(n345), .Y(n348) );
  FAx1_ASAP7_75t_R U407 ( .A(n348), .B(n347), .CI(n346), .SN(n364) );
  MAJIxp5_ASAP7_75t_R U408 ( .A(n363), .B(n365), .C(n364), .Y(n370) );
  NAND2xp33_ASAP7_75t_R U409 ( .A(in_reg[7]), .B(w_reg[5]), .Y(n371) );
  MAJIxp5_ASAP7_75t_R U410 ( .A(n368), .B(n370), .C(n371), .Y(n426) );
  NAND2xp33_ASAP7_75t_R U411 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n402) );
  NAND2xp33_ASAP7_75t_R U412 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n386) );
  FAx1_ASAP7_75t_R U413 ( .A(n351), .B(n350), .CI(n349), .SN(n352) );
  INVxp33_ASAP7_75t_R U414 ( .A(n352), .Y(n385) );
  INVxp33_ASAP7_75t_R U415 ( .A(n353), .Y(n356) );
  MAJIxp5_ASAP7_75t_R U416 ( .A(n356), .B(n355), .C(n354), .Y(n373) );
  INVxp33_ASAP7_75t_R U417 ( .A(n373), .Y(n361) );
  INVxp33_ASAP7_75t_R U418 ( .A(n357), .Y(n359) );
  FAx1_ASAP7_75t_R U419 ( .A(n360), .B(n359), .CI(n358), .SN(n374) );
  NAND2xp33_ASAP7_75t_R U420 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n372) );
  MAJIxp5_ASAP7_75t_R U421 ( .A(n361), .B(n374), .C(n372), .Y(n387) );
  INVxp33_ASAP7_75t_R U422 ( .A(n387), .Y(n362) );
  MAJIxp5_ASAP7_75t_R U423 ( .A(n386), .B(n385), .C(n362), .Y(n401) );
  INVxp33_ASAP7_75t_R U424 ( .A(n363), .Y(n366) );
  FAx1_ASAP7_75t_R U425 ( .A(n366), .B(n365), .CI(n364), .SN(n367) );
  INVxp33_ASAP7_75t_R U426 ( .A(n367), .Y(n403) );
  MAJx2_ASAP7_75t_R U427 ( .A(n402), .B(n401), .C(n403), .Y(n438) );
  INVxp33_ASAP7_75t_R U428 ( .A(n368), .Y(n369) );
  FAx1_ASAP7_75t_R U429 ( .A(n371), .B(n370), .CI(n369), .SN(n437) );
  FAx1_ASAP7_75t_R U430 ( .A(n374), .B(n373), .CI(n372), .SN(n389) );
  NAND2xp33_ASAP7_75t_R U431 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n388) );
  INVxp33_ASAP7_75t_R U432 ( .A(n375), .Y(n377) );
  MAJIxp5_ASAP7_75t_R U433 ( .A(n378), .B(n377), .C(n376), .Y(n390) );
  INVxp33_ASAP7_75t_R U434 ( .A(n390), .Y(n379) );
  FAx1_ASAP7_75t_R U435 ( .A(n389), .B(n388), .CI(n379), .SN(n380) );
  INVxp33_ASAP7_75t_R U436 ( .A(n380), .Y(n396) );
  INVxp33_ASAP7_75t_R U437 ( .A(n381), .Y(n382) );
  MAJx2_ASAP7_75t_R U438 ( .A(n384), .B(n383), .C(n382), .Y(n395) );
  NAND2xp33_ASAP7_75t_R U439 ( .A(in_reg[7]), .B(w_reg[2]), .Y(n394) );
  MAJx2_ASAP7_75t_R U440 ( .A(n396), .B(n395), .C(n394), .Y(n441) );
  NAND2xp33_ASAP7_75t_R U441 ( .A(in_reg[7]), .B(w_reg[3]), .Y(n399) );
  FAx1_ASAP7_75t_R U442 ( .A(n387), .B(n386), .CI(n385), .SN(n397) );
  MAJIxp5_ASAP7_75t_R U443 ( .A(n390), .B(n389), .C(n388), .Y(n398) );
  FAx1_ASAP7_75t_R U444 ( .A(n399), .B(n397), .CI(n398), .SN(n439) );
  MAJIxp5_ASAP7_75t_R U445 ( .A(n393), .B(n392), .C(n391), .Y(n418) );
  FAx1_ASAP7_75t_R U446 ( .A(n396), .B(n395), .CI(n394), .SN(n416) );
  MAJIxp5_ASAP7_75t_R U447 ( .A(n418), .B(n416), .C(n415), .Y(n440) );
  MAJIxp5_ASAP7_75t_R U448 ( .A(n441), .B(n439), .C(n440), .Y(n413) );
  INVxp33_ASAP7_75t_R U449 ( .A(n397), .Y(n400) );
  MAJIxp5_ASAP7_75t_R U450 ( .A(n400), .B(n399), .C(n398), .Y(n412) );
  FAx1_ASAP7_75t_R U451 ( .A(n403), .B(n402), .CI(n401), .SN(n411) );
  MAJIxp5_ASAP7_75t_R U452 ( .A(n413), .B(n412), .C(n411), .Y(n436) );
  MAJIxp5_ASAP7_75t_R U453 ( .A(n438), .B(n437), .C(n436), .Y(n425) );
  INVxp33_ASAP7_75t_R U454 ( .A(n404), .Y(n405) );
  MAJx2_ASAP7_75t_R U455 ( .A(n407), .B(n406), .C(n405), .Y(n429) );
  INVxp33_ASAP7_75t_R U456 ( .A(n408), .Y(n409) );
  AOI21xp33_ASAP7_75t_R U457 ( .A1(n409), .A2(in_reg[6]), .B(n423), .Y(n428)
         );
  NAND2xp33_ASAP7_75t_R U458 ( .A(in_reg[7]), .B(w_reg[6]), .Y(n427) );
  FAx1_ASAP7_75t_R U459 ( .A(n429), .B(n428), .CI(n427), .SN(n424) );
  INVxp33_ASAP7_75t_R U460 ( .A(n424), .Y(n410) );
  FAx1_ASAP7_75t_R U461 ( .A(n426), .B(n425), .CI(n410), .SN(n236) );
  INVxp33_ASAP7_75t_R U462 ( .A(n411), .Y(n414) );
  FAx1_ASAP7_75t_R U463 ( .A(n414), .B(n413), .CI(n412), .SN(n235) );
  INVxp33_ASAP7_75t_R U464 ( .A(n415), .Y(n417) );
  FAx1_ASAP7_75t_R U465 ( .A(n418), .B(n417), .CI(n416), .SN(n234) );
  INVxp33_ASAP7_75t_R U466 ( .A(n419), .Y(n420) );
  FAx1_ASAP7_75t_R U467 ( .A(n422), .B(n421), .CI(n420), .SN(n232) );
  NAND3xp33_ASAP7_75t_R U468 ( .A(in_reg[7]), .B(w_reg[7]), .C(n423), .Y(n431)
         );
  OAI21xp33_ASAP7_75t_R U469 ( .A1(in_reg[7]), .A2(n423), .B(n431), .Y(n434)
         );
  MAJIxp5_ASAP7_75t_R U470 ( .A(n426), .B(n425), .C(n424), .Y(n435) );
  INVxp33_ASAP7_75t_R U471 ( .A(n435), .Y(n432) );
  MAJIxp5_ASAP7_75t_R U472 ( .A(n429), .B(n428), .C(n427), .Y(n433) );
  AO21x1_ASAP7_75t_R U473 ( .A1(n434), .A2(n432), .B(n433), .Y(n430) );
  OAI211xp5_ASAP7_75t_R U474 ( .A1(n434), .A2(n432), .B(n431), .C(n430), .Y(
        n215) );
  FAx1_ASAP7_75t_R U475 ( .A(n435), .B(n434), .CI(n433), .SN(n214) );
  FAx1_ASAP7_75t_R U476 ( .A(n438), .B(n437), .CI(n436), .SN(n213) );
  FAx1_ASAP7_75t_R U477 ( .A(n441), .B(n440), .CI(n439), .SN(n212) );
  FAx1_ASAP7_75t_R U478 ( .A(n444), .B(n443), .CI(n442), .SN(n211) );
  FAx1_ASAP7_75t_R U479 ( .A(n446), .B(n445), .CI(n447), .SN(n210) );
  NAND2xp33_ASAP7_75t_R U480 ( .A(in_reg[3]), .B(w_reg[0]), .Y(n448) );
  AO21x1_ASAP7_75t_R U481 ( .A1(n449), .A2(n448), .B(n447), .Y(n209) );
endmodule

